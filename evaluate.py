"""Run paired baseline comparisons and save CSV data and a queue plot."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path

import matplotlib
import numpy as np

from traffic.controllers import fixed_time, max_queue
from traffic.demand import generate_arrivals
from traffic.evaluation import metrics, run_episode
from traffic.simulator import SignalConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
LABELS = {"stationary": "Stationary", "abrupt": "Abrupt shift", "recurring": "Recurring"}


def plot_queues(histories, demand, path):
    fig, axes = plt.subplots(len(histories), 2, figsize=(13, 3.1 * len(histories) + 1.2),
                             sharey="row", sharex=True, squeeze=False, layout="constrained")
    for row, (kind, controllers) in enumerate(histories.items()):
        for ax, (name, queues) in zip(axes[row], controllers.items()):
            minutes = np.arange(len(queues)) / 60
            for i, (label, color) in enumerate([("North–South", "#08689d"), ("East–West", "#db5b18")]):
                ax.plot(minutes, queues[:, i], label=label, color=color, lw=1, alpha=0.94)
            changes = []
            if kind == "abrupt":
                changes = [demand[kind]["shift_s"]]
            elif kind == "recurring":
                half = demand[kind]["period_s"] // 2
                changes = range(half, len(queues), half)
            for t in changes:
                ax.axvline(t / 60, color="#56646d", lw=1, ls="--", zorder=0)
            ax.set_title(f"{LABELS[kind]}  /  {name}", loc="left", fontweight="bold", pad=8)
            ax.set_xlim(0, len(queues) / 60)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
               frameon=False, ncol=2)
    fig.supxlabel("Elapsed time (minutes)   ·   Dashed lines mark demand changes", fontsize=11)
    fig.supylabel("Queued vehicles", fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(config, demand, output):
    if not demand:
        raise ValueError("Select at least one demand scenario")
    signal = SignalConfig(**config["signal"])
    seed, duration = config["seed"], config["duration_s"]
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(config["fixed_green_s"]) is not int or config["fixed_green_s"] <= 0:
        raise ValueError("fixed_green_s must be a positive integer")
    controllers = {
        "Fixed-Time": partial(fixed_time, target_green_s=config["fixed_green_s"]),
        "Max-Queue": max_queue,
    }
    histories, rows = {}, []
    output.mkdir(parents=True, exist_ok=True)
    for kind, settings in demand.items():
        arrivals = generate_arrivals(kind, duration, seed, **settings)
        histories[kind] = {}
        for name, controller in controllers.items():
            env = run_episode(arrivals, signal, controller)
            histories[kind][name] = env.queue_history
            rows.append({"demand": kind, "controller": name, "seed": seed, "duration_s": duration,
                         "arrivals_veh": int(arrivals.sum()), **metrics(env)})
        trace = np.column_stack((np.arange(duration), arrivals, *histories[kind].values()))
        np.savetxt(output / f"{kind}.csv", trace, delimiter=",", fmt="%d", comments="",
                   header="t_s,arrivals_ns,arrivals_ew,fixed_ns,fixed_ew,max_queue_ns,max_queue_ew")

    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot_queues(histories, demand, output / "queues.png")
    settings = {"simulation": config, "demand": demand}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print((output / "metrics.csv").read_text(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/simulation.json")
    parser.add_argument("--demand", type=Path, default=ROOT / "configs/demand.json")
    parser.add_argument("--seed", type=int, help="Override the simulation seed")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.seed is not None:
        config["seed"] = args.seed
    evaluate(config, json.loads(args.demand.read_text()), args.output)


if __name__ == "__main__":
    main()
