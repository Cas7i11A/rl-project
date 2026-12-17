"""Validate the checkpoint-by-traffic grid and summarize paired DQN effects."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib.figure import Figure

from run_branches import ARMS, CONDITIONS, MATCHED_ARMS
from traffic.demand import generate_arrivals
from traffic.experiment import fingerprint, write_csv
from traffic.simulator import DECISION_S


def collect(root):
    meta = json.loads((root / "manifest.json").read_text())
    cfg, design = meta["config"], meta["design"]
    arms = MATCHED_ARMS if "matched_decay" in meta else ARMS
    steps = design["decisions"]
    test_steps = design["evaluation_decisions"]
    trials = []
    for i, condition in enumerate(CONDITIONS):
        rates = cfg["workloads"]["abrupt"]["rates"][i]

        def digest(length, seed):
            return fingerprint(generate_arrivals("stationary", length * DECISION_S, seed, rates=[rates]))

        tests = [digest(test_steps, seed) for seed in design["evaluation_seeds"]]
        for seed in design["checkpoints"]:
            frozen = None
            for arrival in design["arrival_seeds"]:
                path = root / condition / str(seed) / f"{arrival}.json"
                cell = json.loads(path.read_text())
                rows = cell["rows"]
                if (cell["condition"] != condition or cell["checkpoint"] != seed
                        or cell["traffic_seed"] != arrival or cell["tests"] != tests
                        or cell["arrivals"] != digest(steps, arrival)
                        or tuple(r["arm"] for r in rows) != arms):
                    raise ValueError(f"Invalid pairing at {path}")
                if frozen is None:
                    frozen = rows[0]["test_delays"]
                if rows[0]["test_delays"] != frozen or rows[0]["changed"]:
                    raise ValueError(f"Frozen policy differs at {path}")
                for r in rows:
                    updates = 0 if r["arm"] == "frozen" else steps
                    draws = updates * cfg["agent"]["batch_size"]
                    if (r["updates"] != updates or r["draws"] != draws
                            or not 0 <= r["fresh"] <= draws
                            or (draws and (r["fresh_share"] != r["fresh"]/draws or not np.isfinite(r["loss"])))
                            or r["probe_size"] != rows[0]["probe_size"]
                            or not 0 <= r["changed"] <= r["probe_size"]
                            or r["shift"] != rows[0]["shift"]
                            or r["queue"] != r["delay"] / (steps * DECISION_S)
                            or len(r["test_delays"]) != len(tests)
                            or r["test_queue"] != sum(r["test_delays"]) / (test_steps * DECISION_S * len(tests))):
                        raise ValueError(f"Invalid learning or evaluation record at {path}")
                    r["disagreement"] = r["changed"] / r["probe_size"]
                    trials.append(dict(condition=condition, checkpoint=seed, traffic_seed=arrival, **r))
    return trials


def summarize(trials):
    group, contrasts = [], []
    arms = tuple(dict.fromkeys(r["arm"] for r in trials))
    seeds = sorted({r["checkpoint"] for r in trials})
    arrivals = sorted({r["traffic_seed"] for r in trials})
    for condition in CONDITIONS:
        data = {arm: [r for r in trials if r["condition"] == condition and r["arm"] == arm]
                for arm in arms}
        for arm, rows in data.items():
            averages = {k: mean(r[k] for r in rows) if rows[0][k] is not None else None
                        for k in ("delay", "queue", "test_queue", "fresh_share", "disagreement",
                                  "loss", "decay", "shift", "switches", "served")}
            group.append(dict(condition=condition, arm=arm, **averages))
            for control in arms:
                if arm == control:
                    continue
                for metric in ("delay", "test_queue"):
                    def difference(row_key, key):
                        def average(method):
                            return mean(r[metric] for r in data[method] if r[row_key] == key)
                        return average(control) - average(arm)
                    values = [difference("checkpoint", s) for s in seeds]
                    traffic = [difference("traffic_seed", a) for a in arrivals]
                    base = mean(r[metric] for r in data[control])
                    contrasts.append(dict(condition=condition, arm=arm, control=control,
                                          metric=metric, saving=mean(values), pct=100*mean(values)/base,
                                          wins=sum(d > 0 for d in values), ties=values.count(0),
                                          traffic_wins=sum(d > 0 for d in traffic),
                                          **{f"seed_{s}": d for s, d in zip(seeds, values)},
                                          **{f"arrival_{a}": d for a, d in zip(arrivals, traffic)}))
    return group, contrasts


def plot(root, contrasts):
    fig = Figure(figsize=(9, 3.2), layout="constrained")
    meta = json.loads((root / "manifest.json").read_text())
    cap = meta["high_decay"]
    labels = {"frozen": "Frozen weights", "fixed": "Fixed 3", "adaptive": "Adaptive 8",
              "fixed_high": f"Fixed {cap:.2f}", "adaptive_high": f"Adaptive {cap:.2f}",
              "fixed_matched": f"Fixed {meta.get('matched_decay', 0):.2f}"}
    for ax, condition in zip(fig.subplots(1, 2, sharey=True, sharex=True), CONDITIONS):
        selected = [r for r in contrasts if r["condition"] == condition and
                    r["control"] == "uniform" and r["metric"] == "delay"]
        names = [labels[r["arm"]] for r in selected]
        ax.axvline(0, color="#46586a", lw=1)
        for i, row in enumerate(selected):
            vals = [v for k, v in row.items() if k.startswith("seed_")]
            y = len(selected)-i
            ax.scatter(vals, y + np.linspace(-.17, .17, len(vals)), s=28, color="#618ba8", alpha=.8)
            ax.scatter(row["saving"], y, marker="D", s=54, color="#00685e", edgecolor="white", zorder=3)
        ax.set_yticks(range(len(names), 0, -1), names)
        ax.set_title("Directional reversal" if condition == "reversal" else "Unchanged demand",
                     color="#152e41", weight="bold", fontsize=12)
        ax.set_xlabel("Delay saved vs uniform (vehicle-seconds)")
        ax.set_ylim(.4, len(names)+.6)
        ax.grid(axis="y", color="#dae5e9", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#243d50")
    for ext in ("svg", "png"):
        fig.savefig(root / f"effects.{ext}", dpi=175)


def check_draws(root, snapshots, trials):
    """Reproduce fresh-draw counts from the saved RNG via CDF thresholds."""
    import hashlib
    import torch

    meta = json.loads((root / "manifest.json").read_text())
    cfg, design = meta["config"], meta["design"]
    replay, n = cfg["replay"], cfg["agent"]["capacity"]
    size = design["decisions"]
    ranks = np.arange(1, size+1)
    for seed in design["checkpoints"]:
        path = snapshots / "abrupt" / "uniform" / str(seed) / "resume.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["snapshots"][str(seed)]:
            raise ValueError(f"Snapshot mismatch for {seed}")
        state = torch.load(path, map_location="cpu", weights_only=True)["replay"]
        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng"]
        draws = rng.random((size, cfg["agent"]["batch_size"]))
        prefix = np.roll(state["counts"].numpy(), -state["observed"] % replay["long_steps"], axis=0)
        for row in trials:
            if row["checkpoint"] != seed or row["arm"] == "frozen":
                continue
            rates = cfg["workloads"]["abrupt"]["rates"][CONDITIONS.index(row["condition"])]
            counts = generate_arrivals("stationary", size * DECISION_S, row["traffic_seed"], rates=[rates])
            counts = counts.reshape(size, DECISION_S, 2).sum(axis=1)
            total = np.vstack(([0, 0], prefix, counts)).cumsum(axis=0)

            def rates_over(k):
                return (total[k:] - total[:-k])[-size:] / (DECISION_S*k)

            long = rates_over(replay["long_steps"])
            short = rates_over(replay["short_steps"])
            shift = np.abs(short-long).sum(axis=1) / np.maximum(long.sum(axis=1), 1e-12)
            fraction = ((shift-replay["noise_floor"])/replay["shift_scale"]).clip(0, 1)
            arm = row["arm"]
            if arm.startswith("adaptive"):
                cap = meta["high_decay"] if arm.endswith("_high") else replay["max_decay"]
                decay = replay["min_decay"] + fraction*(cap-replay["min_decay"])
            else:
                const = {"uniform": 0, "fixed": replay["fixed_decay"],
                         "fixed_high": meta["high_decay"], "fixed_matched": meta.get("matched_decay")}
                decay = np.full(size, const[arm])
            np.testing.assert_allclose([shift.mean(), decay.mean()], [row["shift"], row["decay"]])
            a = decay / (n-1)
            p = np.divide(np.expm1(-a*ranks), np.expm1(-a*n), out=ranks/n, where=a != 0)
            if np.count_nonzero(draws < p[:, None]) != row["fresh"]:
                raise ValueError(f"Fresh draw count mismatch for {arm}, seed {seed}")
    print("Snapshot hashes, detector means and replay draw counts reproduced.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/branches"))
    parser.add_argument("--snapshots", type=Path, help="Optional full-run root for sampling audit")
    args = parser.parse_args()
    root = args.root
    trials = collect(root)
    if args.snapshots:
        check_draws(root, args.snapshots, trials)
    summary, paired = summarize(trials)
    for name, rows in (("trials", trials), ("summary", summary), ("paired", paired)):
        write_csv(root / f"{name}.csv", rows, rows[0].keys())
    plot(root, paired)
    print(f"Verified {len(trials)} continuations, {sum(t['updates'] for t in trials)} updates, "
          f"{sum(t['draws'] for t in trials)} samples.")


if __name__ == "__main__":
    main()
