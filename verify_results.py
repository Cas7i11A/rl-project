"""Audit the 100k matrix, reproduce frozen evaluations and rescore saved queue histories."""
import argparse
import csv
import json
from pathlib import Path

import torch

from traffic.experiment import Experiment, METHODS
from traffic.workloads import measure


def verify(root, output):
    torch.set_num_threads(1)
    config = json.loads((root / "manifest.json").read_text())["config"]
    summaries = []
    verified = 0
    for workload in config["workloads"]:
        for seed in config["seeds"]:
            for method in METHODS:
                path = root / workload / method / str(seed)
                result = json.loads((path / "result.json").read_text())
                run = Experiment(config, workload, method, seed, "cpu")
                run.restore(path / "resume.pt")
                policy = torch.load(path / "policy.pt", map_location="cpu", weights_only=True)
                if not run.env.done or not all(torch.equal(policy["state_dict"][k], v)
                                               for k, v in run.agent.online.state_dict().items()):
                    raise ValueError(f"Incomplete or inconsistent policy at {path}")
                stats, _ = measure(run.env, run.shifts, config["window"])
                if result["train"] != stats or result["evaluation"] != run.evaluate():
                    raise ValueError(f"Metrics did not reproduce at {path}")
                verified += 1
                if not run.shifts:
                    continue
                for horizon in [100, 250, 500, 1000, 2000]:
                    stats, _ = measure(run.env, run.shifts, horizon)
                    summaries.append(dict(workload=workload, seed=seed, method=method,
                                          decisions=horizon, delay=stats["post_delay_veh_s"],
                                          mean_queue=stats["post_avg_queue"]))
        print(f"Verified {verified} runs through {workload}", flush=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/cpu-100k"))
    parser.add_argument("--output", type=Path, default=Path("report/windows.csv"))
    args = parser.parse_args()
    verify(args.root, args.output)
