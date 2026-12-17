"""Verify a complete Phase 3 matrix and compare replay methods within training seed."""

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

from plot_suite import paired_runs
from traffic.simulator import DECISION_S


METHODS = ("uniform", "fixed", "adaptive")


def read_run(root, cfg, workload, seed, method):
    path = root / workload / method / str(seed)
    result = json.loads((path / "result.json").read_text())
    steps = cfg["steps"]
    agent = cfg["agent"]
    updates = max(0, steps - max(agent["learning_starts"], agent["batch_size"] - 1))
    expected = dict(seed=seed, method=method, workload=workload, steps=steps, updates=updates)
    if any(result[key] != value for key, value in expected.items()):
        raise ValueError(f"Run identity or update count differs in {path}")
    if sorted(row["seed"] for row in result["evaluation"]) != sorted(cfg["evaluation_seeds"]):
        raise ValueError(f"Wrong held-out seeds in {path}")

    with (path / "progress.csv").open() as stream:
        log = list(csv.DictReader(stream))
    if [int(r["step"]) for r in log] != [*range(cfg["log_interval"], steps, cfg["log_interval"]), steps]:
        raise ValueError(f"Missing progress data in {path}")
    samples = sum(int(row[f"age_{i}"]) for row in log for i in range(10))
    if samples != updates * agent["batch_size"]:
        raise ValueError(f"Wrong replay sample count in {path}")
    if any(r["loss"] and not isfinite(float(r["loss"])) for r in log):
        raise ValueError(f"Non-finite training loss in {path}")
    train = result["train"]
    if sum(int(r["delay_veh_s"]) for r in log) != train["delay_veh_s"]:
        raise ValueError(f"Inconsistent training delay in {path}")
    with (path / "adaptation.csv").open() as stream:
        post = list(csv.DictReader(stream))
    if sum(int(r["delay_veh_s"]) for r in post) != (train["post_delay_veh_s"] or 0):
        raise ValueError(f"Inconsistent post-shift delay in {path}")
    for row, horizon in [(train, steps)] + [(r, cfg["evaluation_steps"]) for r in result["evaluation"]]:
        if not isclose(row["avg_queue_veh"] * horizon * DECISION_S, row["delay_veh_s"]):
            raise ValueError(f"Inconsistent mean queue in {path}")
    return result


def compare(controls, adaptive):
    """Positive differences indicate less delay or a shorter queue with adaptive replay."""
    if len(controls) != len(adaptive) or not controls:
        raise ValueError("Require one control for every adaptive result")
    differences = [x - y for x, y in zip(controls, adaptive)]
    return dict(control_mean=mean(controls), adaptive_mean=mean(adaptive),
                mean_reduction=mean(differences),
                reduction_pct=100 * mean(differences) / mean(controls) if mean(controls) else None,
                paired_sd=stdev(differences) if len(differences) > 1 else None,
                wins=sum(d > 0 for d in differences), ties=differences.count(0),
                n_seeds=len(differences))


def analyze(root):
    cfg = json.loads((root / "manifest.json").read_text())["config"]
    comparisons, per_seed = [], []
    for workload, spec in cfg["workloads"].items():
        values = {m: [] for m in METHODS}
        for seed in cfg["seeds"]:
            runs = paired_runs(read_run(root, cfg, workload, seed, m) for m in METHODS)
            for run in runs:
                metrics = dict(train_delay=run["train"]["delay_veh_s"],
                               held_out_queue=mean(e["avg_queue_veh"] for e in run["evaluation"]))
                if spec.get("changes"):
                    metrics["train_post_delay"] = run["train"]["post_delay_veh_s"]
                    metrics["held_out_post_queue"] = mean(e["post_avg_queue"] for e in run["evaluation"])
                values[run["method"]].append(metrics)
                per_seed.append(dict(workload=workload, seed=seed, method=run["method"], **metrics))
        for metric in values["adaptive"][0]:
            adaptive = [row[metric] for row in values["adaptive"]]
            for control in ("uniform", "fixed"):
                scores = [row[metric] for row in values[control]]
                comparisons.append(dict(workload=workload, metric=metric, control=control,
                                        **compare(scores, adaptive)))

    for filename, rows in (("paired.csv", comparisons), ("per_seed.csv", per_seed)):
        with (root / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Completed suite directory")
    pairs = analyze(parser.parse_args().output)
    print(f"Verified full suite and wrote {len(pairs)} comparisons")
