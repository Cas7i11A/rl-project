"""Launch paired, resumable replay experiments, one independent process per worker."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
from time import perf_counter

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

from traffic.experiment import CONFIG, METHODS, configure_worker, run_one, settings, write_json


def validate(config):
    for field in ("steps", "evaluation_steps", "log_interval", "checkpoint_interval", "window"):
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if config["checkpoint_interval"] % config["log_interval"]:
        raise ValueError("checkpoint_interval must be a multiple of log_interval")
    for field in ("seeds", "evaluation_seeds"):
        values = config[field]
        if (not values or len(values) != len(set(values))
                or any(type(s) is not int or s < 0 for s in values)):
            raise ValueError(f"{field} must contain distinct nonnegative integers")
    if set(config["seeds"]) & set(config["evaluation_seeds"]):
        raise ValueError("Training and evaluation seeds must be disjoint")
    if not config["workloads"] or not set(config["workloads"]) <= {"abrupt", "recurring", "stationary", "surge"}:
        raise ValueError("Unknown or missing workloads")


def launch(config, root, device, workers, workloads, methods, minutes=None):
    start = perf_counter()
    deadline = None if minutes is None else start + minutes * 60
    validate(config)
    if workers < 1 or (minutes is not None and minutes <= 0):
        raise ValueError("Workers and wall time must be positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Request a GPU with CUDA PyTorch or use --device cpu")
    if len(set(methods)) != len(methods) or len(set(workloads)) != len(workloads):
        raise ValueError("Do not schedule duplicate runs")
    if not set(workloads) <= config["workloads"].keys() or not set(methods) <= set(METHODS):
        raise ValueError("Unknown workload or method")
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    identity = dict(config=config, device=device, torch=str(torch.__version__), numpy=np.__version__)
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Run settings or software differ. Use a different --output directory")
    else:
        write_json(manifest, identity)

    pending = [(w, m, s) for w in workloads for s in config["seeds"] for m in methods
               if not (root / w / m / str(s) / "result.json").exists()]
    print(f"{len(pending)} runs pending on {workers} {device} worker(s)", flush=True)
    if not pending:
        return
    completed = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                             initializer=configure_worker, initargs=(device,)) as pool:
        futures = {pool.submit(run_one, config, root, *job, device, deadline): job for job in pending}
        for future in as_completed(futures):
            status = future.result()
            if status == "finished":
                completed += 1
                print(f"{completed}/{len(pending)} finished", *futures[future], flush=True)
    elapsed = perf_counter() - start
    session = dict(host=platform.node(), python=platform.python_version(),
                   job=os.getenv("SLURM_JOB_ID"), workers=workers, device=device,
                   gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                   methods=list(methods), workloads=list(workloads), pending_at_start=len(pending),
                   finished=completed, remaining=len(pending)-completed, elapsed_s=elapsed)
    write_json(root / "last_launch.json", session)
    print(session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG / "suite.json")
    parser.add_argument("--output", type=Path, default=Path("results/suite"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--workloads", nargs="+", help="Default order prioritizes abrupt and recurring")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--evaluation-seeds", type=int, nargs="+")
    parser.add_argument("--evaluation-steps", type=int)
    parser.add_argument("--minutes", type=float, help="Pause on a log boundary, leaving time for saving")
    args = parser.parse_args()
    config = settings(args.config)
    for key in ("steps", "seeds", "evaluation_steps", "evaluation_seeds"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    args.output.mkdir(parents=True, exist_ok=True)
    # A single coordinator owns the output directory while its workers run.
    with (args.output / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another launch is writing to this directory")
        launch(config, args.output, args.device, args.workers,
               args.workloads or list(config["workloads"]), args.methods, args.minutes)


if __name__ == "__main__":
    main()
