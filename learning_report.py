"""Build the learning figure and self-contained viewer from paired test outcomes."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from matplotlib.figure import Figure

from traffic.experiment import write_csv


def summarize(root):
    cfg = json.loads((root / "manifest.json").read_text())["config"]
    with (root / "episodes.csv").open() as file:
        rows = list(csv.DictReader(file))
    for test in cfg["evaluation_seeds"]:
        subset = [r for r in rows if int(r["test"]) == test]
        expected = {("Fixed-Time", ""), ("Max-Queue", "")}
        expected.update((f"DQN {s}", str(seed)) for seed in cfg["seeds"] for s in cfg["checkpoints"])
        if (len(subset) != len(expected) or {(r["controller"], r["seed"]) for r in subset} != expected
                or len({r["arrivals"] for r in subset}) != 1):
            raise ValueError(f"Missing or unpaired episodes for {test}")
    metrics = ("avg_queue_veh", "delay_veh_s", "avg_wait_s", "p95_wait_s", "switches_h", "throughput_veh_h")
    seeds = []
    for step in cfg["checkpoints"]:
        for seed in cfg["seeds"]:
            part = [r for r in rows if r["step"] == str(step) and r["seed"] == str(seed)]
            seeds.append(dict(step=step, seed=seed, **{k: mean(float(r[k]) for r in part) for k in metrics}))
    write_csv(root / "per_seed.csv", seeds, seeds[0].keys())
    return cfg, seeds, rows


def viewer(root, out, rows):
    raw = (root / "decisions.json").read_text()
    demo = json.loads(raw)
    for label, history in demo["controllers"].items():
        row, = [r for r in rows if r["controller"] == label and int(r["test"]) == demo["test"]
                and r["seed"] in ("", str(demo["train"]))]
        total = delay = 0
        for arrivals, r in zip(demo["arrivals"], history):
            delay -= r["reward"]
            total += sum(arrivals)
            if (not r["legal"][r["action"]] or total != r["served"] + sum(r["after"])
                    or delay != r["delay"]):
                raise ValueError(f"Inconsistent decision for {label}")
        if len(history) != len(demo["arrivals"]) or delay != int(row["delay_veh_s"]):
            raise ValueError(f"Viewer delay mismatch for {label}")
    template = (Path(__file__).parent / "traffic" / "viewer-template.html.in").read_text()
    (out / "signal-demo.html").write_text(template.replace("__RECORDS__", raw.replace("</", "<\\/")))


def plot(cfg, seeds, rows, out):
    fig = Figure(figsize=(9.5, 3.35), layout="constrained")
    left, right = fig.subplots(1, 2)
    checkpoints = cfg["checkpoints"]
    for ax, steps in ((left, checkpoints), (right, checkpoints[2:])):
        x = [s / 1000 for s in steps]
        for seed in cfg["seeds"]:
            values = [r["avg_queue_veh"] for r in seeds if r["seed"] == seed and r["step"] in steps]
            ax.plot(x, values, color="#a3bdc8", lw=1.2, marker=".", ms=6, alpha=.85)
        avg = [mean(r["avg_queue_veh"] for r in seeds if r["step"] == s) for s in steps]
        ax.plot(x, avg, marker="o", color="#00685e", ms=6, lw=2.5, label="Mean DQN")
        for name, color in (("Max-Queue", "#b15022"), ("Fixed-Time", "#334863")):
            if ax is right and name == "Fixed-Time":
                continue
            level = mean(float(r["avg_queue_veh"]) for r in rows if r["controller"] == name)
            ax.axhline(level, color=color, ls="--", lw=1.7, label=name)
        ax.set_xticks(x)
        ax.set_xlabel("Training decisions (thousands)")
        ax.grid(axis="y", color="#dae5e9", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#243d50")
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    left.set_title("Mean queue in vehicles", loc="left", color="#152e41", weight="bold")
    left.set_ylim(bottom=0)
    right.set_title("Closer view from 4,000 decisions", loc="left", color="#152e41", weight="bold")
    for ext in ("svg", "png"):
        fig.savefig(out / f"learning.{ext}", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/learning"))
    parser.add_argument("--out", type=Path, default=Path("report"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config, seed_rows, episodes = summarize(args.root)
    viewer(args.root, args.out, episodes)
    plot(config, seed_rows, episodes, args.out)
