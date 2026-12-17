"""Train one CPU DQN per stationary demand scenario, without evaluation rollouts."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from traffic.demand import generate_arrivals
from traffic.dqn import DQN, DQNConfig, choose_action, encode
from traffic.evaluation import metrics
from traffic.replay import Transition, UniformReplay
from traffic.simulator import DECISION_S, Intersection, SignalConfig


ROOT = Path(__file__).resolve().parent


def train(config, signal, rates, replay_factory=UniformReplay):
    """Return a trained agent, episode metrics, individual losses and runtime."""
    cfg = DQNConfig(**config["agent"])
    seed = config["train_seed"]
    budget = config["train_steps"]
    duration = config["episode_s"]
    if type(budget) is not int or budget <= 0:
        raise ValueError("train_steps must be a positive integer")
    if type(duration) is not int or duration <= 0 or duration % DECISION_S:
        raise ValueError("episode_s must be a positive multiple of five")
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(seed)
    # Keep exploration independent of the first Poisson trace even for the same seed.
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    agent = DQN(cfg)
    replay = replay_factory(cfg.capacity, seed)
    episodes, losses = [], []
    steps = 0
    start = perf_counter()
    while steps < budget:
        arrival_seed = seed + len(episodes)
        seconds = min(duration, (budget - steps) * DECISION_S)
        arrivals = generate_arrivals("stationary", seconds, arrival_seed, rates=[rates])
        env = Intersection(arrivals, signal)
        obs = env.observe()
        state = encode(obs, cfg)
        episode_reward = 0
        first_update = len(losses)
        while not env.done:
            epsilon = cfg.epsilon(steps)
            action = choose_action(agent.online, state, obs.action_mask, epsilon, rng)
            obs, reward, truncated = env.step(action)
            next_state = encode(obs, cfg)
            # Trace exhaustion is a time limit. Save the pre-reset state and its
            # continuing signal mask. The simulator has no absorbing failure state.
            replay.add(Transition(
                state, action, reward, next_state, env.continuation_mask,
                terminated=False, truncated=truncated, timestamp_s=steps * DECISION_S,
            ))
            steps += 1
            state = next_state
            episode_reward += reward
            if steps > cfg.learning_starts and len(replay) >= cfg.batch_size:
                loss = agent.update(replay.sample(cfg.batch_size), steps)
                losses.append({"step": steps, "loss": loss})

        elapsed = perf_counter() - start
        episode_losses = [r["loss"] for r in losses[first_update:]]
        episodes.append({
            "episode": len(episodes) + 1, "step": steps, "arrival_seed": arrival_seed,
            "duration_s": seconds, "epsilon": epsilon, "episode_reward": episode_reward,
            "mean_loss": np.mean(episode_losses) if episode_losses else None,
            **metrics(env), "elapsed_s": elapsed, "steps_per_s": steps / elapsed,
        })
    elapsed = perf_counter() - start
    speed = {"steps": steps, "updates": len(losses), "training_s": elapsed,
             "steps_per_s": steps / elapsed}
    return agent, episodes, losses, speed


def plot_training(histories, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for name, episodes in histories.items():
        x = [e["step"] for e in episodes]
        axes[0].plot(x, [e["episode_reward"] for e in episodes], label=name.capitalize())
        axes[1].plot(x, [e["mean_loss"] for e in episodes])
    axes[0].set_title("Episode reward (negative delay in vehicle-seconds)")
    axes[1].set_title("Mean Huber loss per episode")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("Training decisions")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(config, simulation, output):
    signal = SignalConfig(**simulation["signal"])
    output.mkdir(parents=True, exist_ok=True)
    histories, runtime = {}, {}
    for name, rates in config["scenarios"].items():
        agent, episodes, losses, speed = train(config, signal, rates)
        histories[name] = episodes
        runtime[name] = speed
        write_csv(output / f"{name}_episodes.csv", episodes, episodes[0].keys())
        write_csv(output / f"{name}_loss.csv", losses, ["step", "loss"])
        torch.save({
            "state_dict": agent.online.state_dict(), "agent": asdict(agent.cfg),
            "signal": asdict(signal), "rates": rates, "train_seed": config["train_seed"],
            "steps": speed["steps"],
        }, output / f"{name}.pt")
        print(name, speed, flush=True)

    settings = {"config": config, "simulation": simulation, "runtime": runtime,
                "torch": str(torch.__version__), "numpy": np.__version__}
    (output / "training.json").write_text(json.dumps(settings, indent=2) + "\n")
    plot_training(histories, output / "learning.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dqn.json")
    parser.add_argument("--simulation", type=Path, default=ROOT / "configs/simulation.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/dqn")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reward-divisor", type=float, help="Use 1 for the unscaled control")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.steps is not None:
        config["train_steps"] = args.steps
    if args.seed is not None:
        config["train_seed"] = args.seed
    if args.reward_divisor is not None:
        config["agent"]["reward_divisor"] = args.reward_divisor
    run(config, json.loads(args.simulation.read_text()), args.output)


if __name__ == "__main__":
    main()
