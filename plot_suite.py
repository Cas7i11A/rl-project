"""Summarize completed replay experiments and render the four Phase 3 figures."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import warnings

import numpy as np


WORKLOADS = ("abrupt", "recurring", "stationary", "surge")
METHODS = {
    "uniform": ("Uniform", "#3366AB"),
    "fixed": ("Fixed recency", "#C75A08"),
    "adaptive": ("Adaptive", "#008475"),
}
METRICS = ("avg_queue_veh", "delay_veh_s", "post_delay_veh_s", "post_avg_queue",
           "adaptation_delta", "throughput_veh", "throughput_veh_h", "switches_h",
           "unserved_veh", "avg_wait_s", "p95_wait_s")
FIELDS = ("split", "workload", "method", "n_seeds", "steps", *METRICS, "queue_sd")


def _traces(run):
    key = f"{run['workload']} / {run['method']} / training seed {run['seed']}"
    evaluation = {row.get("seed"): row.get("arrival_sha256") for row in run["evaluation"]}
    if (not run.get("arrival_sha256") or not evaluation or None in evaluation
            or not all(evaluation.values()) or len(evaluation) != len(run["evaluation"])):
        raise ValueError(f"Missing arrival fingerprints or invalid held-out seeds for {key}")
    return run["arrival_sha256"], evaluation


def paired_runs(results):
    """Keep each workload's intersection of completed seeds and verify paired traces."""
    by_workload = defaultdict(lambda: defaultdict(dict))
    for run in results:
        workload, method, seed = run["workload"], run["method"], run["seed"]
        cohort = by_workload[workload][seed]
        if method in cohort:
            raise ValueError(f"Duplicate run for {workload} / {method} / training seed {seed}")
        cohort[method] = run

    selected = []
    for workload, cohorts in by_workload.items():
        methods = set().union(*cohorts.values())
        for seed, runs in cohorts.items():
            missing = methods.difference(runs)
            if missing:
                warnings.warn(f"{workload} omits unpaired training seed {seed}. "
                              f"Missing completed runs for {', '.join(sorted(missing))}.")
                continue
            if len(runs) > 1:
                traces = [_traces(run) for run in runs.values()]
                if any(pair != traces[0] for pair in traces[1:]):
                    raise ValueError(f"Arrival hashes or held-out seeds differ across methods "
                                     f"for {workload} / training seed {seed}")
            selected.extend(runs.values())
    return selected


def _mean(values):
    valid = [float(x) for x in values if x is not None and x != ""]
    return float(np.mean(valid)) if valid else None


def summarize(results):
    """Each trained policy has equal weight, regardless of the number of test traces."""
    groups = defaultdict(list)
    for run in results:
        for split, rows in (("train", [run["train"]]), ("held_out", run["evaluation"])):
            if rows:
                key = (split, run["workload"], run["method"])
                groups[key].append({k: _mean(r.get(k) for r in rows) for k in METRICS})

    output = []
    for (split, workload, method), models in groups.items():
        row = dict(split=split, workload=workload, method=method,
                   n_seeds=len(models), steps=results[0]["steps"])
        for key in METRICS:
            row[key] = _mean(model[key] for model in models)
        queues = [m["avg_queue_veh"] for m in models]
        row["queue_sd"] = float(np.std(queues, ddof=1)) if len(queues) > 1 else None
        output.append(row)
    return output


def _read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _series(rows, x, y, width=1):
    """Group only observed coordinates, leaving pre-update values undefined."""
    bins = defaultdict(list)
    for row in rows:
        bins[int(row[x]) // width].append(row)
    xs, ys = [], []
    for i in sorted(bins):
        xs.append(_mean(r[x] for r in bins[i]))
        ys.append(_mean(r[y] for r in bins[i]))
    return xs, np.array(ys, dtype=float)


def _panel(rows, cols, title, methods, height=2.5, width=5, mark_changes=False):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(max(cols * width, 8), rows * height + 0.9), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False)
    fig.suptitle(title, fontsize=14, fontweight="bold", color="#1E3448")
    handles = [Line2D([], [], color=METHODS[m][1], lw=3, label=METHODS[m][0]) for m in methods]
    if mark_changes:
        handles.append(Line2D([], [], color="#778899", ls="--", label="Demand change"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE5EB", linewidth=0.8)
        ax.tick_params(labelsize=9, colors="#31455C")
    return fig, axes


def _progress_plots(root, workloads, methods, progress, shifts):
    changes = any(shifts.values())
    learning, plots = _panel(len(workloads), 2, "Online training", methods, mark_changes=changes)
    replay, diagnostics = _panel(len(workloads), 4, "Replay during training", methods,
                                 width=3.65, mark_changes=changes)
    fields = [("avg_queue_veh", "Mean queue (vehicles)"), ("loss", "Huber loss"),
              ("shift", "Estimated demand shift"), ("decay", "Decay parameter"),
              ("mean_age", "Mean normalized age")]
    for i, workload in enumerate(workloads):
        for ax, (field, heading) in zip([*plots[i], *diagnostics[i]], fields):
            ax.set_title(heading if i == 0 else "", fontsize=11)
            if ax in (plots[i, 0], diagnostics[i, 0]):
                ax.set_ylabel(workload.capitalize(), fontweight="bold")
            if i == len(workloads) - 1:
                ax.set_xlabel("Training decisions")
            for boundary in shifts[workload]:
                ax.axvline(boundary, color="#778899", lw=1, ls="--")
            # All methods observe the same arrivals. Show their common signal in gray.
            for method in methods:
                data = progress[workload, method]
                if data:
                    steps, values = _series(data, "step", field)
                    color = "#46596C" if field == "shift" else METHODS[method][1]
                    ax.plot(steps, values, color=color, lw=1.4, marker="." if len(steps) < 3 else "")
                    if field == "shift":
                        break
            ax.set_xlim(left=0)
            ax.locator_params(axis="x", nbins=5)
            # Leave the zero-decay uniform line visible above the bottom spine.
            ax.set_ylim(bottom=-0.03 * ax.get_ylim()[1] if field == "decay" else 0)
        ax = diagnostics[i, -1]
        if i == 0:
            ax.set_title("Share of sampled ages (%)", fontsize=11)
        if i == len(workloads) - 1:
            ax.set_xlabel("Normalized age (0 = newest)")
        for method in methods:
            counts = np.array([sum(float(r[f"age_{j}"] or 0) for r in progress[workload, method])
                               for j in range(10)])
            if counts.sum():
                ax.stairs(counts * 100 / counts.sum(), np.linspace(0, 1, 11),
                          color=METHODS[method][1], linewidth=1.9, baseline=None)
        ax.set_ylim(bottom=0)
    learning.savefig(root / "learning.png", dpi=150)
    replay.savefig(root / "replay.png", dpi=150)


def _adaptation(root, workloads, methods, responses):
    active = [w for w in workloads if any(responses[w, m] for m in methods)]
    if not active:
        return  # Stationary runs have no post-shift observations.
    fig, panels = _panel(1, len(active), "Online response after demand changes", methods, height=3.2)
    for ax, workload in zip(panels[0], active):
        ax.set_title(workload.capitalize())
        for method in methods:
            rows = responses[workload, method]
            if rows:
                # Average within each post-shift interval across all observed shifts and seeds.
                width = 1 + max(int(r["offset"]) for r in rows) // 80
                x, y = _series(rows, "offset", "queue", width)
                ax.plot(x, y, color=METHODS[method][1], lw=1.6, marker="." if len(x) < 3 else "")
        ax.set_xlabel("Decisions after change")
        ax.set_ylim(bottom=0)
    panels[0, 0].set_ylabel("Mean queue (vehicles)")
    fig.savefig(root / "adaptation.png", dpi=150)


def _comparison(root, workloads, methods, summary):
    held = {(r["workload"], r["method"]): r for r in summary if r["split"] == "held_out"}
    if not held:
        return
    post = [w for w in workloads if any(held.get((w, m), {}).get("post_avg_queue") is not None
                                        for m in methods)]
    columns = [("avg_queue_veh", workloads, "Full trace")]
    if post:
        columns.append(("post_avg_queue", post, "Post-shift windows"))
    fig, panels = _panel(1, len(columns), "Frozen policies on held-out arrivals", methods,
                         height=3.6, width=5.8)
    width = 0.78 / len(methods)
    for ax, (field, names, title) in zip(panels[0], columns):
        ax.set_title(title, fontsize=11)
        for j, method in enumerate(methods):
            for i, workload in enumerate(names):
                value = held.get((workload, method), {}).get(field)
                if value is not None:
                    center = i + (j - (len(methods) - 1) / 2) * width
                    ax.bar(center, value, width * 0.94, color=METHODS[method][1])
        ax.set_xticks(range(len(names)), [w.capitalize() for w in names])
        ax.set_ylabel("Mean queue (vehicles)")
    fig.savefig(root / "comparison.png", dpi=150)


def report(root):
    root = Path(root)
    files = sorted(root.glob("*/*/*/result.json"))
    results = paired_runs(json.loads(path.read_text()) for path in files)
    if len({r["steps"] for r in results}) > 1:
        raise ValueError("Separate results with different training budgets before aggregating")
    progress, responses, shifts = defaultdict(list), defaultdict(list), defaultdict(set)
    for run in results:
        key = run["workload"], run["method"]
        folder = root / run["workload"] / run["method"] / str(run["seed"])
        progress[key].extend(_read_rows(folder / "progress.csv"))
        events = _read_rows(folder / "adaptation.csv")
        responses[key].extend(events)
        shifts[key[0]].update(int(r["shift_step"]) for r in events)
    summary = summarize(results)
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    if not results:
        warnings.warn(f"No comparable completed runs under {root}. Figures were not updated.")
        return []
    workloads = [w for w in WORKLOADS if any(r["workload"] == w for r in results)]
    methods = [m for m in METHODS if any(r["method"] == m for r in results)]
    _progress_plots(root, workloads, methods, progress, shifts)
    _adaptation(root, workloads, methods, responses)
    _comparison(root, workloads, methods, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Root with completed run folders")
    args = parser.parse_args()
    records = report(args.output)
    print(f"Wrote {len(records)} summary rows to {args.output}")
