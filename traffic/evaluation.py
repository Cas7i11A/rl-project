"""Replay a trace and summarize the measured queue and waiting times."""

import numpy as np

from .simulator import Intersection


def run_episode(arrivals, config, controller):
    env = Intersection(arrivals, config)
    obs = env.observe()
    while not env.done:
        obs, _, _ = env.step(controller(obs))
    return env


def metrics(env):
    """Waiting-time statistics cover departures. Queueing delay covers everyone."""
    if not env.done:
        raise ValueError("Finish the episode before calculating metrics")
    delay = int(env.queue_history.sum())
    waits = env.waits_s
    return {
        "avg_queue_veh": delay / env.time_s,
        "delay_veh_s": delay,
        "avg_wait_s": float(np.mean(waits)) if waits else None,
        "p95_wait_s": float(np.percentile(waits, 95)) if waits else None,
        "throughput_veh": len(waits),
        "throughput_veh_h": len(waits) * 3600 / env.time_s,
        "switches": env.switches,
        "switches_h": env.switches * 3600 / env.time_s,
        "unserved_veh": sum(map(len, env.queues)),
    }
