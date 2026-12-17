"""Evaluate frozen checkpoints and both traditional controllers on paired traces."""

import argparse
import csv
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from traffic.controllers import fixed_time, max_queue
from traffic.demand import generate_arrivals
from traffic.dqn import DQNConfig, choose_action, encode, q_network
from traffic.evaluation import metrics, run_episode
from traffic.simulator import DECISION_S, SignalConfig


ROOT = Path(__file__).resolve().parent


def greedy_controller(checkpoint):
    cfg = DQNConfig(**checkpoint["agent"])
    policy = q_network(cfg)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval().requires_grad_(False)

    def act(obs):
        return choose_action(policy, encode(obs, cfg), obs.action_mask, epsilon=0.0)

    return act


def summarize(rows):
    """Average episode-level metrics across arrival seeds, retaining queue variability."""
    groups = {}
    for row in rows:
        key = (row["scenario"], row["controller"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (scenario, controller), group in groups.items():
        result = {"scenario": scenario, "controller": controller, "n_seeds": len(group)}
        for field in ("episode_reward", "avg_queue_veh", "delay_veh_s", "throughput_veh",
                      "throughput_veh_h", "switches_h", "unserved_veh", "avg_wait_s", "p95_wait_s"):
            values = [r[field] for r in group if r[field] is not None]
            result[field] = float(np.mean(values)) if values else None
        result["queue_sd"] = float(np.std([r["avg_queue_veh"] for r in group], ddof=1)) if len(group) > 1 else None
        summary.append(result)
    return summary


@torch.inference_mode()
def evaluate(run_dir, output, seeds=None, duration_s=None):
    settings = json.loads((run_dir / "training.json").read_text())
    config, simulation = settings["config"], settings["simulation"]
    torch.set_num_threads(config["cpu_threads"])
    seeds = config["evaluation_seeds"] if seeds is None else seeds
    duration_s = simulation["duration_s"] if duration_s is None else duration_s
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one evaluation seed, without duplicates")
    total_s = config["train_steps"] * DECISION_S
    n_episodes = (total_s + config["episode_s"] - 1) // config["episode_s"]
    first = config["train_seed"]
    if any(first <= s < first + n_episodes for s in seeds):
        raise ValueError("Evaluation seeds overlap training arrivals")

    signal = SignalConfig(**simulation["signal"])
    rows = []
    start = perf_counter()
    for name, rates in config["scenarios"].items():
        checkpoint = torch.load(run_dir / f"{name}.pt", map_location="cpu", weights_only=True)
        if (checkpoint["signal"] != asdict(signal) or checkpoint["rates"] != rates
                or checkpoint["train_seed"] != first or checkpoint["steps"] != config["train_steps"]
                or checkpoint["agent"] != asdict(DQNConfig(**config["agent"]))):
            raise ValueError(f"Inconsistent checkpoint and training settings for {name}")
        controllers = {
            "Fixed-Time": partial(fixed_time, target_green_s=simulation["fixed_green_s"]),
            "Max-Queue": max_queue,
            "DQN": greedy_controller(checkpoint),
        }
        for seed in seeds:
            arrivals = generate_arrivals("stationary", duration_s, seed, rates=[rates])
            digest = hashlib.sha256(arrivals.astype("<i8", copy=False).tobytes()).hexdigest()
            for controller, act in controllers.items():
                env = run_episode(arrivals, signal, act)
                stats = metrics(env)
                rows.append({"scenario": name, "controller": controller, "seed": seed,
                             "duration_s": duration_s, "arrivals_veh": int(arrivals.sum()),
                             "arrival_sha256": digest, "episode_reward": -stats["delay_veh_s"],
                             **stats})

    elapsed = perf_counter() - start
    summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    for filename, records in (("evaluation.csv", rows), ("summary.csv", summary)):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    evaluation = {"seeds": seeds, "duration_s": duration_s, "evaluation_s": elapsed,
                  "reward_divisor": DQNConfig(**config["agent"]).reward_divisor}
    (output / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    print((output / "summary.csv").read_text(), end="")
    print(f"Evaluation took {elapsed:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/dqn")
    parser.add_argument("--output", type=Path, help="Defaults to the run directory")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--duration-s", type=int)
    args = parser.parse_args()
    evaluate(args.run_dir, args.output or args.run_dir, args.seeds, args.duration_s)


if __name__ == "__main__":
    main()
