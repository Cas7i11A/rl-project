"""Deterministic baseline controllers. Both see only the current observation."""

from .simulator import Action, Observation


def _choose(obs, prefer_switch):
    keep, switch = obs.action_mask
    if switch and (prefer_switch or not keep):
        return Action.SWITCH
    if keep:
        return Action.KEEP
    raise ValueError("No legal action at the end of an episode")


def fixed_time(obs: Observation, target_green_s=28):
    """Switch at the first legal decision on or after the green target."""
    return _choose(obs, obs.green_s >= target_green_s)


def max_queue(obs: Observation):
    """Favor the longer queue, retaining the current green on ties."""
    current = obs.direction
    return _choose(obs, obs.queues[1 - current] > obs.queues[current])
