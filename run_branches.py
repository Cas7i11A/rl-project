"""Controlled DQN continuations from full uniform-replay snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from math import expm1
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from traffic.demand import generate_arrivals
from traffic.dqn import choose_action, encode
from traffic.evaluation import run_episode
from traffic.experiment import Experiment, configure_worker, fingerprint, write_json
from traffic.simulator import DECISION_S

ARMS = ("frozen", "uniform", "fixed", "adaptive", "fixed_high", "adaptive_high")
MATCHED_ARMS = ("frozen", "uniform", "fixed_matched", "adaptive_high")
CONDITIONS = ("reversal", "unchanged")


def calibrated_decay(n, k, probability, *, average=False):
    """Solve the full-ring geometric CDF once, outside the learning loop."""
    uniform = (k + 1) / (2 * n) if average else k / n
    if not 0 < k < n or not uniform < probability < 1:
        raise ValueError("Require a recent subset and a target above its uniform probability")
    lo, hi = 0., 1.

    def mass(decay):
        a = decay / (n - 1)
        if average:
            # Mean probability that a sample was collected after the branch.
            return np.expm1(-a * np.arange(1, k + 1)).mean() / expm1(-n * a)
        return expm1(-k * a) / expm1(-n * a)

    while mass(hi) < probability:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if mass(mid) < probability:
            lo = mid
        else:
            hi = mid
    return hi


def branch(run, suffix, arm, high, matched=None):
    """Apply only a sampling intervention, or suppress updates in the frozen control."""
    if arm not in ARMS + ("fixed_matched",) or not run.env.done or len(run.replay) != run.cfg.capacity:
        raise ValueError("Require a known arm and a complete, full-buffer checkpoint")
    run.env.extend(suffix)
    run.trace = np.concatenate((run.trace, suffix))
    ring = run.replay
    ring.method = "uniform" if arm == "frozen" else arm.split("_")[0]
    if arm == "fixed_matched":
        ring.cfg = replace(ring.cfg, fixed_decay=matched)
    if arm.endswith("_high"):
        ring.cfg = replace(ring.cfg, fixed_decay=high, max_decay=high)
    # observe() refreshes the decay before the very first draw.
    start, tick, updates = run.step, run.env.time_s, run.updates
    switches, departures = run.env.switches, len(run.env.waits_s)
    before = len(run.history)
    fresh = []

    def count_new(batch):
        fresh.append(int(np.count_nonzero(batch["timestamp_s"] >= tick)))

    steps = len(suffix) // DECISION_S
    run.advance(start + steps, learn=arm != "frozen", on_sample=count_new)
    logs = run.history[before:]
    draws = len(fresh) * run.cfg.batch_size
    if run.updates - updates != len(fresh) or len(fresh) != (0 if arm == "frozen" else steps):
        raise ValueError("Unexpected gradient update count")
    delay = int(run.env.queue_history[tick:].sum())
    if delay != sum(row["delay_veh_s"] for row in logs):
        raise ValueError("Inconsistent continuation boundary")
    return dict(arm=arm, delay=delay, queue=delay / len(suffix),
                switches=run.env.switches - switches, served=len(run.env.waits_s) - departures,
                updates=len(fresh), draws=draws, fresh=sum(fresh), fresh_share=sum(fresh)/draws if draws else None,
                loss=float(np.mean([r["loss"] for r in logs])) if draws else None,
                decay=float(np.mean([r["decay"] for r in logs])) if draws else None,
                shift=float(np.mean([r["shift"] for r in logs])))


@torch.inference_mode()
def evaluate(run, traces, probe=None):
    """Greedy rollout and changes on the frozen controller's two-action test states."""
    network = run.agent.online.eval()
    states, actions, delays = [], [], []

    def greedy(obs):
        state = encode(obs, run.cfg)
        action = choose_action(network, state, obs.action_mask)
        if probe is None and all(obs.action_mask):
            states.append(state)
            actions.append(int(action))
        return action

    for trace in traces:
        env = run_episode(trace, run.signal, greedy)
        delays.append(int(env.queue_history.sum()))
    if probe is None:
        probe = torch.from_numpy(np.stack(states)), torch.tensor(actions)
        changed = 0
    else:
        # Use the same single-state forward path as the rollout, including at ties.
        changed = sum(int(network(s).argmax()) != int(a) for s, a in zip(*probe))
    return dict(test_delays=delays, test_queue=sum(delays) / sum(map(len, traces)),
                changed=changed, probe_size=len(probe[0])), probe


def run_cell(job):
    root, output, meta, seed, traffic_seed, condition = job
    path = output / condition / str(seed) / f"{traffic_seed}.json"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg, design = meta["config"], meta["design"]
    rates = cfg["workloads"]["abrupt"]["rates"][CONDITIONS.index(condition)]

    def trace(length, rng_seed):
        return generate_arrivals("stationary", length * DECISION_S, rng_seed, rates=[rates])

    suffix = trace(design["decisions"], traffic_seed)
    tests = [trace(design["evaluation_decisions"], s) for s in design["evaluation_seeds"]]
    rows, probe = [], None
    for arm in (MATCHED_ARMS if "matched_decay" in meta else ARMS):
        run = Experiment(cfg, "abrupt", "uniform", seed, "cpu")
        run.restore(root / "abrupt" / "uniform" / str(seed) / "resume.pt")
        row = branch(run, suffix, arm, meta["high_decay"], meta.get("matched_decay"))
        score, probe = evaluate(run, tests, probe)
        rows.append(dict(**row, **score))
    write_json(path, dict(checkpoint=seed, traffic_seed=traffic_seed, condition=condition,
                          arrivals=fingerprint(suffix), tests=list(map(fingerprint, tests)), rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/cpu-100k"))
    parser.add_argument("--output", type=Path, default=Path("results/branches"))
    parser.add_argument("--config", type=Path, default=Path("configs/branches.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = perf_counter()
    cfg = json.loads((args.root / "manifest.json").read_text())["config"]
    design = json.loads(args.config.read_text())
    seeds = design["checkpoints"]
    all_seeds = cfg["seeds"] + cfg["evaluation_seeds"] + design["arrival_seeds"] + design["evaluation_seeds"]
    if (not set(seeds) <= set(cfg["seeds"]) or len(seeds) != len(set(seeds))
            or len(set(all_seeds)) != len(all_seeds) or design["decisions"] % cfg["log_interval"]
            or cfg["steps"] % cfg["log_interval"]):
        parser.error("Check seed separation, checkpoint availability and log alignment")
    high = calibrated_decay(cfg["agent"]["capacity"], design["recent_decisions"], design["peak_probability"])
    hashes = {str(s): hashlib.sha256((args.root / "abrupt" / "uniform" / str(s) /
                                      "resume.pt").read_bytes()).hexdigest() for s in seeds}
    meta = dict(config=cfg, design=design, high_decay=high, snapshots=hashes,
                torch=str(torch.__version__), numpy=np.__version__)
    if "calibration_share" in design:
        meta["matched_decay"] = calibrated_decay(cfg["agent"]["capacity"], design["decisions"],
                                                 design["calibration_share"], average=True)
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        parser.error("Incompatible continuation experiment. Use a fresh output path")
    write_json(manifest, meta)
    jobs = [(args.root, args.output, meta, s, t, c) for c in CONDITIONS
            for s in seeds for t in design["arrival_seeds"]]
    jobs = [job for job in jobs if not
            (args.output / job[-1] / str(job[-3]) / f"{job[-2]}.json").exists()]
    if not jobs:
        print("All cells already complete")
        return
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=configure_worker, initargs=("cpu",)) as pool:
        for i, _ in enumerate(pool.map(run_cell, jobs), 1):
            if i % 5 == 0:
                print(f"{i}/{len(jobs)} cells complete", flush=True)
    session = dict(seconds=perf_counter()-start, workers=args.workers, job=os.getenv("SLURM_JOB_ID"))
    write_json(args.output / "last_launch.json", session)
    print(session)


if __name__ == "__main__":
    main()
