"""Measure aggregate steady-state throughput with independent training processes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
from time import perf_counter

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import torch

from traffic.experiment import CONFIG, METHODS, Experiment, configure_worker, memory, settings, write_json


def plan(result, minutes):
    """Estimate equal budgets for one complete matrix, leaving room for overhead."""
    cfg = result["config"]
    runs = len(METHODS) * len(cfg["workloads"]) * len(cfg["seeds"])
    interval = cfg["checkpoint_interval"]
    for row in result["benchmarks"]:
        speed = row["decisions_s"]
        # An incomplete final wave can still cost a whole worker group's time.
        workers = row["workers"]
        slots = ((runs + workers - 1) // workers) * workers
        affordable = minutes * 60 * speed / (1.25 * slots)
        steps = min(cfg["steps"], int(affordable // interval) * interval)
        estimate = 1.25 * steps * slots / speed / 60
        print(f'{row["device"]} x {workers}: {runs} runs x {steps:,} decisions, '
              f'estimated {estimate:.1f} minutes with 25% overhead')


def init_benchmark(device, barrier):
    global ready
    ready = barrier
    configure_worker(device)


def measure_worker(config, device, seed, warmup, steps):
    experiment = Experiment(config, "recurring", "adaptive", seed, device)
    experiment.advance(warmup)
    before = experiment.updates
    if device == "cuda":
        torch.cuda.synchronize()
    ready.wait(timeout=180)
    start = perf_counter()
    experiment.advance(warmup + steps)
    if device == "cuda":
        torch.cuda.synchronize()
    finish = perf_counter()
    return dict(start=start, finish=finish, updates=experiment.updates - before,
                **memory(device))


def benchmark(config, device, workers, steps):
    cfg = config["agent"]
    warmup = max(cfg["learning_starts"], cfg["batch_size"]) + 100
    config = dict(config, steps=steps + warmup)
    context = mp.get_context("spawn")
    barrier = context.Barrier(workers)
    start = perf_counter()
    with ProcessPoolExecutor(workers, mp_context=context, initializer=init_benchmark,
                             initargs=(device, barrier)) as pool:
        tasks = [pool.submit(measure_worker, config, device, 123 + i, warmup, steps)
                 for i in range(workers)]
        stats = [f.result() for f in tasks]
    total = perf_counter() - start
    span = max(r["finish"] for r in stats) - min(r["start"] for r in stats)
    return dict(device=device, workers=workers, warmup_per_worker=warmup,
                steps_per_worker=steps, elapsed_s=span, with_startup_s=total,
                decisions_s=steps * workers / span,
                updates_s=sum(r["updates"] for r in stats) / span,
                sum_peak_rss_mib=sum(r["peak_rss_mib"] for r in stats),
                sum_peak_cuda_reserved_mib=sum(r["peak_cuda_reserved_mib"] for r in stats),
                sum_peak_cuda_allocated_mib=sum(r["peak_cuda_allocated_mib"] for r in stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu"])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--config", type=Path, default=CONFIG / "suite.json")
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    parser.add_argument("--plan-only", action="store_true", help="Read existing --output measurements")
    parser.add_argument("--minutes", type=float, default=105, help="Planning target including overhead")
    args = parser.parse_args()
    if min(args.workers) < 1 or args.steps < 1 or args.minutes <= 0:
        parser.error("Workers, minutes and timed steps must be positive")
    if args.plan_only:
        plan(json.loads(args.output.read_text()), args.minutes)
        return
    config = settings(args.config)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result = dict(host=platform.node(), python=platform.python_version(), torch=str(torch.__version__),
                  job=os.getenv("SLURM_JOB_ID"), device_name=None, config=config, benchmarks=[])
    for device in args.devices:
        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable, benchmark requires a CUDA build and allocation")
            result["device_name"] = torch.cuda.get_device_name(0)
        for workers in args.workers:
            row = benchmark(config, device, workers, args.steps)
            result["benchmarks"].append(row)
            write_json(args.output, result)
            print(row, flush=True)
    plan(result, args.minutes)


if __name__ == "__main__":
    main()
