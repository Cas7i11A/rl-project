"""Build manuscript diagnostics from a verified Phase 3 run directory."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib.figure import Figure

from analyze_pairs import METHODS, analyze
from plot_suite import report
from traffic.age_replay import AgeReplay
from traffic.controllers import fixed_time, max_queue
from traffic.evaluation import run_episode
from traffic.experiment import fingerprint
from traffic.simulator import DECISION_S, SignalConfig
from traffic.workloads import make_trace, measure


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def new_mass(n, k, decay):
    """P(rank < k) for a single draw from n equally spaced transitions."""
    if not 0 <= k <= n or not n > 0 or decay < 0:
        raise ValueError("Invalid occupancy, post-change count or decay")
    if n == 1 or decay == 0:
        return k / n
    a = decay / (n - 1)
    return float(np.expm1(-a * k) / np.expm1(-a * n))


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def diagnostics(root, cfg):
    """Recompute the conditional mass using the actual observed prefix at each shift."""
    rows = []
    for w, spec in cfg["workloads"].items():
        if not spec["changes"]:
            continue
        for seed in cfg["seeds"]:
            trace, shifts = make_trace(w, cfg["steps"], seed, spec)
            run = root / w / "adaptive" / str(seed)
            meta = json.loads((run / "result.json").read_text())
            if fingerprint(trace) != meta["arrival_sha256"] or shifts != meta["shifts"]:
                raise ValueError(f"Unexpected training trace for {run}")
            counts = trace.reshape(-1, DECISION_S, 2).sum(axis=1)
            logs = {int(row["step"]): row for row in read_csv(run / "progress.csv")}
            cap = cfg["agent"]["capacity"]
            for start, stop in zip(shifts, shifts[1:] + [cfg["steps"]]):
                # Only past counts enter the detector. Change labels are for scoring only.
                detector = AgeReplay(1, seed, "adaptive", cfg["replay"])
                for count in counts[max(0, start - detector.cfg.long_steps):start]:
                    detector.observe(count)
                interval = cfg["log_interval"]
                window = min(cfg["window"], stop - start)
                if start % interval or window % interval or start < cfg["agent"]["learning_starts"]:
                    raise ValueError("Report requires post-warmup shifts and windows aligned with logs")
                for j in range(0, window, interval):
                    values = []
                    for i in range(start + j, start + j + interval):
                        detector.observe(counts[i])
                        n = min(cap, i + 1)
                        k = min(i + 1 - start, n)
                        masses = [new_mass(n, k, d) for d in (0, detector.cfg.fixed_decay, detector.decay)]
                        values.append([detector.shift, detector.decay, *masses])
                    stats = np.mean(values, axis=0)
                    log = logs[start + j + interval]
                    np.testing.assert_allclose(stats[:2], [float(log["shift"]), float(log["decay"])],
                                               atol=1e-10)
                    rows.append(dict(workload=w, seed=seed, shift_step=start, offset_end=j+interval,
                                     discrepancy=stats[0], decay=stats[1], age=float(log["mean_age"]),
                                     **dict(zip(METHODS, stats[2:]))))
    return rows


def controls(root, cfg):
    """Apply both Phase 1 controllers to the exact held-out Phase 3 traces."""
    rows = []
    target = json.loads((Path(__file__).parent / "configs/simulation.json").read_text())["fixed_green_s"]
    for w, spec in cfg["workloads"].items():
        traces = {}
        for path in (root / w).glob("*/*/result.json"):
            for r in json.loads(path.read_text())["evaluation"]:
                traces.setdefault(r["seed"], set()).add(r["arrival_sha256"])
        for seed in cfg["evaluation_seeds"]:
            arrivals, shifts = make_trace(w, cfg["evaluation_steps"], seed, spec)
            digest = fingerprint(arrivals)
            if traces[seed] != {digest}:
                raise ValueError(f"Unpaired evaluation trace for {w}, {seed}")
            for name, controller in [("Fixed-Time", partial(fixed_time, target_green_s=target)),
                                     ("Max-Queue", max_queue)]:
                env = run_episode(arrivals, SignalConfig(**cfg["signal"]), controller)
                stats, _ = measure(env, shifts, cfg["window"])
                rows.append(dict(workload=w, seed=seed, controller=name, arrival_sha256=digest, **stats))
    return rows


def plot_effects(root, out):
    # Draw every seed. Convert delay totals to mean queue differences so a
    # workload with four changes is comparable to one with a single change.
    data = read_csv(root / "per_seed.csv")
    fig = Figure(figsize=(7.1, 2.65), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, metric, title in zip(axes, ("train_post_delay", "held_out_queue"),
                                  ("Online after changes", "Frozen on held-out traces")):
        ax.set_title(title, loc="left", fontsize=10, weight="bold")
        ax.axvline(0, color="#94a3b8", lw=1)
        works = ["abrupt", "recurring", "surge"]
        if metric == "held_out_queue":
            works.append("stationary")
        for j, w in enumerate(works):
            vals = {m: [float(r[metric]) for r in data if r["method"] == m and r["workload"] == w]
                    for m in METHODS}
            diff = np.subtract(vals["uniform"], vals["adaptive"])
            if metric == "train_post_delay":
                run = root / w / "adaptive" / str(next(r["seed"] for r in data if r["workload"] == w))
                diff /= len(read_csv(run / "adaptation.csv")) * DECISION_S
            mu = np.mean(diff)
            ci = 2.7764451 * np.std(diff, ddof=1) / np.sqrt(len(diff))
            ax.scatter(diff, j+np.linspace(-.17,.17,len(diff)), color="#93b9c8", s=20, zorder=2)
            ax.errorbar(mu, j, xerr=ci, fmt="D", color="#0b5160", ms=4, capsize=3, lw=1.3, zorder=3)
        ax.set_yticks(range(len(works)), [w.capitalize() for w in works])
        ax.set_ylim(len(works)-.5, -.5)
        ax.set_xlabel("Uniform − adaptive (vehicles)", fontsize=9)
        ax.tick_params(labelsize=8, length=0)
        ax.grid(axis="y", color="#e5ebef")
        ax.spines[["left", "top", "right"]].set_visible(False)
    fig.savefig(out / "effects.svg")


def plot_response(rows, out):
    fig = Figure(figsize=(7.1, 2.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, col, title in zip(axes, ("decay","adaptive"),
                              ("Adaptive decay", "Post-change share of draws (%)")):
        for w, c in (("abrupt","#025a6c"), ("recurring","#bd531c"), ("surge","#65589c")):
            offsets = sorted({r["offset_end"] for r in rows if r["workload"] == w})
            y = [mean(r[col] for r in rows if r["workload"] == w and r["offset_end"] == k)
                 for k in offsets]
            ax.plot(offsets, np.array(y)*(100 if col=="adaptive" else 1), color=c,
                    label=w.capitalize(), lw=1.6, marker="o", ms=3)
        if col == "adaptive":
            for m, ls in (("uniform",":"), ("fixed","--")):
                ax.plot(offsets, [100*mean(r[m] for r in rows if r["offset_end"] == k) for k in offsets],
                        lw=1.3, ls=ls, color="#404954", label=m.capitalize())
        ax.set_title(title, loc="left", fontsize=10, weight="bold")
        ax.set_xticks(offsets)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("Decisions since change (end of bin)", fontsize=8)
        ax.grid(axis="y",color="#e5ebef")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", frameon=False,
               ncol=5, fontsize=8)
    fig.savefig(out / "detector.svg")


def build(root, out):
    cfg = json.loads((root / "manifest.json").read_text())["config"]
    if len(cfg["seeds"]) != 5:
        raise ValueError("Report uses the t critical value for five paired training seeds")
    out.mkdir(exist_ok=True, parents=True)
    pairs = analyze(root)
    report(root)
    for p in pairs:
        half = 2.7764451 * p["paired_sd"] / np.sqrt(5)
        p.update(ci_low=p["mean_reduction"]-half, ci_high=p["mean_reduction"]+half)
    save(out / "intervals.csv", pairs)
    rows = diagnostics(root, cfg)
    save(out / "replay_mass.csv", rows)
    save(out / "controllers.csv", controls(root, cfg))
    plot_effects(root, out)
    plot_response(rows, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/cpu-100k"))
    parser.add_argument("--out", type=Path, default=Path("report"))
    args = parser.parse_args()
    build(args.root, args.out)
