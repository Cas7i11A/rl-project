"""Exogenous arrival traces and retrospective post-shift measurements."""

import numpy as np

from .demand import generate_arrivals
from .evaluation import metrics
from .simulator import DECISION_S


def make_trace(name, steps, seed, spec):
    """Return arrivals and decision boundaries for scoring, never for replay."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    changes = spec.get("changes", [])
    expected = {"stationary": 0, "abrupt": 1, "surge": 2}
    if name == "recurring":
        if len(changes) < 2:
            raise ValueError("Recurring demand requires at least two changes")
    elif name not in expected or len(changes) != expected[name]:
        raise ValueError(f"Unknown workload or invalid number of changes for {name}")
    rates = spec["rates"]
    if len(rates) != (2 if changes else 1):
        raise ValueError("Expected one rate pair for stationary demand, otherwise two")
    if any(not 0 < f < 1 for f in changes):
        raise ValueError("Change fractions must fall strictly between zero and one")
    shifts = [round(f * steps) for f in changes]
    edges = [0, *shifts, steps]
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Rounded change boundaries must be increasing and interior")

    # A single RNG continues across segments. Only demand changes at an edge.
    rng = np.random.default_rng(seed)
    arrivals = np.empty((steps * DECISION_S, 2), dtype=np.int64)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        arrivals[a * DECISION_S:b * DECISION_S] = generate_arrivals(
            "stationary", (b - a) * DECISION_S, rng, rates=[rates[i % 2]]
        )
    return arrivals, shifts


def measure(env, shifts, window):
    """Score completed decisions after each shift, stopping at the next shift or end.

    Positive adaptation_delta means queues shrank. Compare equal-length halves
    within each window, dropping an odd middle decision, then average by shift.
    """
    summary = metrics(env)
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive number of decisions")
    steps = env.time_s // DECISION_S
    rows, deltas = [], []
    for start, stop in zip(shifts, [*shifts[1:], steps]):
        if not 0 < start < stop <= steps:
            raise ValueError("Shift boundaries must be increasing and interior")
        end = min(stop, start + window)
        history = env.queue_history[start * DECISION_S:end * DECISION_S]
        delay = history.reshape(end - start, DECISION_S, 2).sum(axis=(1, 2))
        half = len(delay) // 2
        if half:
            deltas.append((delay[:half].mean() - delay[-half:].mean()) / DECISION_S)
        for offset, cost in enumerate(delay):
            rows.append({"shift_step": start, "offset": offset,
                         "queue": int(cost) / DECISION_S, "delay_veh_s": int(cost)})

    total = sum(r["delay_veh_s"] for r in rows)
    summary.update(
        post_delay_veh_s=total if rows else None,
        post_avg_queue=total / (len(rows) * DECISION_S) if rows else None,
        adaptation_delta=float(np.mean(deltas)) if deltas else None,
    )
    return summary, rows
