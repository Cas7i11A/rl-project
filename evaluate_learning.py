"""Score each saved greedy DQN on paired recurring traffic and record a class example."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from traffic.controllers import fixed_time, max_queue
from traffic.dqn import DQNConfig, choose_action, encode, q_network
from traffic.evaluation import metrics
from traffic.experiment import fingerprint, write_csv, write_json
from traffic.simulator import DECISION_S, Intersection, SignalConfig
from traffic.workloads import make_trace


@torch.inference_mode()
def rollout(trace, signal, controller, record=False):
    """Return aggregate traffic outcomes and optional before/after decision records."""
    env = Intersection(trace, signal)
    obs = env.observe()
    rows, delay = [], 0
    while not env.done:
        action, values = controller(obs)
        before = obs
        obs, reward, _ = env.step(action)
        delay -= reward
        if record:
            rows.append(dict(q=before.queues, rates=before.arrival_rates, direction=before.direction,
                             green=before.green_s, legal=before.action_mask, action=int(action),
                             values=values, reward=reward, after=obs.queues, delay=delay,
                             served=len(env.waits_s), switches=env.switches))
    scores = metrics(env)
    if (delay != scores["delay_veh_s"]
            or scores["throughput_veh"] + scores["unserved_veh"] != int(trace.sum())):
        raise ValueError("Delay or conservation check failed")
    return scores, rows


def policy(path, config, seed, step):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    cfg = DQNConfig(**config["agent"])
    if (ck["seed"] != seed or ck["steps"] != step or ck["agent"] != config["agent"]
            or ck["signal"] != config["signal"]
            or ck["updates"] != max(0, step - max(cfg.learning_starts, cfg.batch_size - 1))):
        raise ValueError(f"Checkpoint mismatch for {path}")
    model = q_network(cfg).eval().requires_grad_(False)
    model.load_state_dict(ck["state_dict"])

    def greedy(obs):
        state = encode(obs, cfg)
        action = choose_action(model, state, obs.action_mask)
        return action, model(torch.from_numpy(state)).tolist()

    return greedy


def evaluate(root):
    meta = json.loads((root / "manifest.json").read_text())
    cfg = meta["config"]
    signal = SignalConfig(**cfg["signal"])
    records, summary = [], []
    spec = cfg["workloads"]["recurring"]
    traces = {s: make_trace("recurring", cfg["evaluation_steps"], s, spec)
              for s in cfg["evaluation_seeds"]}
    demo_seed = cfg["evaluation_seeds"][0]
    demo_train = cfg["seeds"][0]
    trace, shifts = traces[demo_seed]
    demo = dict(train=demo_train, test=demo_seed, shifts=shifts, seconds=DECISION_S,
                clearance=signal.all_red_s, arrivals=trace.reshape(-1, DECISION_S, 2).sum(axis=1).tolist(),
                controllers={})

    def score(label, controllers, step=None):
        scores = []
        for seed, controller in controllers:
            for test, (arrivals, _) in traces.items():
                record = seed in (None, demo_train) and test == demo_seed
                row, history = rollout(arrivals, signal, controller, record)
                if record:
                    demo["controllers"][label] = history
                scores.append(row)
                records.append(dict(controller=label, step=step, seed=seed, test=test,
                                    arrivals=fingerprint(arrivals), **row))
        summary.append(dict(controller=label, step=step, episodes=len(scores),
                            **{key: mean(r[key] for r in scores) for key in scores[0]}))

    score("Fixed-Time", [(None, lambda obs: (fixed_time(obs), None))])
    score("Max-Queue", [(None, lambda obs: (max_queue(obs), None))])
    for step in cfg["checkpoints"]:
        models = [(s, policy(root / str(s) / f"{step}.pt", cfg, s, step)) for s in cfg["seeds"]]
        score(f"DQN {step}", models, step)
    write_csv(root / "episodes.csv", records, records[0].keys())
    write_csv(root / "summary.csv", summary, summary[0].keys())
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/learning"))
    root = parser.parse_args().root
    torch.set_num_threads(1)
    start = perf_counter()
    demo = evaluate(root)
    write_json(root / "evaluation.json", dict(seconds=perf_counter()-start))
    (root / "decisions.json").write_text(json.dumps(demo, separators=(",", ":"), allow_nan=False))
    print((root / "summary.csv").read_text())
