"""Train standard DQN and save policies at fixed milestones for a separate test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from run_suite import validate
from traffic.experiment import (Experiment, atomic_write, configure_worker, fingerprint,
                                settings, write_csv, write_json)


def train_seed(job):
    root, config, seed = job
    path = root / str(seed)
    if (path / "training.json").exists():
        return
    path.mkdir(exist_ok=True)
    start = perf_counter()
    run = Experiment(config, "recurring", "uniform", seed, "cpu")
    for step in config["checkpoints"]:
        run.advance(step)
        checkpoint = dict(seed=seed, steps=step, updates=run.updates, agent=config["agent"],
                          signal=config["signal"], state_dict=run.agent.online.state_dict())
        atomic_write(path / f"{step}.pt", lambda tmp: torch.save(checkpoint, tmp))
    write_csv(path / "training.csv", run.history, run.history[0].keys())
    write_json(path / "training.json", dict(seed=seed, updates=run.updates,
                                            arrivals=fingerprint(run.trace), steps=run.step,
                                            seconds=perf_counter()-start))
    print(f"Finished seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/learning.json"))
    parser.add_argument("--output", type=Path, default=Path("results/learning"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = settings()
    cfg.update(json.loads(args.config.read_text()))
    validate(cfg)
    steps = cfg["checkpoints"]
    if not steps or steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != cfg["steps"]:
        parser.error("Checkpoints must increase from zero to the full training budget")
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "manifest.json"
    data = dict(config=cfg, torch=str(torch.__version__), numpy=np.__version__,
                workload="recurring", method="uniform")
    if manifest.exists() and json.loads(manifest.read_text()) != data:
        parser.error("Incompatible experiment. Choose a fresh output directory")
    write_json(manifest, data)
    jobs = [(root, cfg, seed) for seed in cfg["seeds"] if not (root / str(seed) / "training.json").exists()]
    if not jobs:
        return
    start = perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=configure_worker, initargs=("cpu",)) as pool:
        list(pool.map(train_seed, jobs))
    log = dict(seconds=perf_counter()-start, job=os.getenv("SLURM_JOB_ID"),
               workers=args.workers, seeds=[job[-1] for job in jobs])
    write_json(root / "launch.json", log)
    print(log)


if __name__ == "__main__":
    main()
