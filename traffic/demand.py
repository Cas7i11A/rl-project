"""Sample external demand separately so every controller can replay the same trace."""

import numpy as np


def demand_rates(kind, duration_s, rates, *, shift_s=None, period_s=None):
    """Return one pair of Poisson intensities (NS, EW) per second."""
    if type(duration_s) is not int or duration_s <= 0:
        raise ValueError("duration_s must be a positive integer")
    if kind not in ("stationary", "abrupt", "recurring"):
        raise ValueError(f"Unknown demand type: {kind}")
    rates = np.asarray(rates, dtype=float)
    pairs = 1 if kind == "stationary" else 2
    if rates.shape != (pairs, 2) or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError(f"Expected {pairs} finite, nonnegative NS/EW rate pairs")

    if kind == "stationary":
        return np.repeat(rates, duration_s, axis=0)
    seconds = np.arange(duration_s)
    if kind == "abrupt":
        if type(shift_s) is not int or not 0 < shift_s < duration_s:
            raise ValueError("shift_s must be an integer inside the simulation")
        second_regime = seconds >= shift_s
    else:
        if type(period_s) is not int or period_s <= 0 or period_s % 2:
            raise ValueError("period_s must be a positive even integer")
        second_regime = seconds % period_s >= period_s // 2
    return rates[second_regime.astype(int)]


def generate_arrivals(kind, duration_s, seed, **settings):
    """Draw independent counts for both directions using a local random generator."""
    means = demand_rates(kind, duration_s, **settings)
    return np.random.default_rng(seed).poisson(means)
