"""One-second FIFO queue dynamics with decisions every five seconds."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np


DECISION_S = 5


class Action(IntEnum):
    KEEP = 0
    SWITCH = 1


@dataclass(frozen=True)
class SignalConfig:
    min_green_s: int = 10
    max_green_s: int = 60
    all_red_s: int = 2
    arrival_window_s: int = 60

    def __post_init__(self):
        if any(type(value) is not int for value in vars(self).values()):
            raise ValueError("All timing values must be integer seconds")
        if self.min_green_s <= 0 or self.all_red_s < 0 or self.arrival_window_s <= 0:
            raise ValueError("Green time and window must be positive, clearance nonnegative")
        # Both the initial phase and phases following clearance must have
        # at least one legal decision boundary in [min_green_s, max_green_s].
        for clearance in (0, self.all_red_s):
            extra = -(clearance + self.min_green_s) % DECISION_S
            if self.min_green_s + extra > self.max_green_s:
                raise ValueError("No legal switch time on the five-second decision grid")


@dataclass(frozen=True)
class Observation:
    queues: tuple[int, int]
    direction: int  # 0 is NS, 1 is EW. During all-red this is the upcoming green.
    green_s: int
    red_remaining_s: int
    arrival_rates: tuple[float, float]
    action_mask: tuple[bool, bool]  # (Keep, Switch)


class Intersection:
    """A single episode. The input trace has columns NS and EW and starts at t=0."""

    def __init__(self, arrivals, config=SignalConfig()):
        trace = np.asarray(arrivals)
        if (trace.ndim != 2 or trace.shape[1] != 2 or len(trace) == 0
                or len(trace) % DECISION_S or not np.issubdtype(trace.dtype, np.integer)
                or (trace < 0).any()):
            raise ValueError("Expected nonnegative integer counts of shape (5*n, 2), n >= 1")
        self._arrivals = trace.copy()
        self.config = config
        self.time_s = 0
        self.direction = 0
        self.green_s = 0
        self.red_remaining_s = 0
        self.switches = 0
        self.queues = (deque(), deque())
        self.waits_s = []
        self.queue_history = np.zeros(trace.shape, dtype=np.int64)

    def extend(self, arrivals):
        """Continue a completed time limit without resetting signal, queues or history."""
        if not self.done:
            raise ValueError("Finish the current trace before extending it")
        suffix = Intersection(arrivals, self.config)
        self._arrivals = np.concatenate((self._arrivals, suffix._arrivals))
        self.queue_history = np.concatenate((self.queue_history, suffix.queue_history))

    @property
    def done(self):
        return self.time_s == len(self._arrivals)

    @property
    def action_mask(self):
        if self.done:
            return (False, False)
        return self.continuation_mask

    @property
    def continuation_mask(self):
        """Signal constraints independent of the artificial end of the trace."""
        if self.red_remaining_s:
            return (True, False)
        # Force switching before another full decision would violate max green.
        return (self.green_s + DECISION_S <= self.config.max_green_s,
                self.green_s >= self.config.min_green_s)

    def observe(self):
        start = max(0, self.time_s - self.config.arrival_window_s)
        past = self._arrivals[start:self.time_s]
        rates = tuple(past.mean(axis=0)) if len(past) else (0.0, 0.0)
        return Observation(
            (len(self.queues[0]), len(self.queues[1])),
            self.direction, self.green_s, self.red_remaining_s, rates, self.action_mask,
        )

    def step(self, action):
        """Apply one legal action and return (observation, reward, done)."""
        if self.done:
            raise RuntimeError("Episode already finished")
        action = Action(action)
        if not self.action_mask[action]:
            raise ValueError(f"Illegal action {action.name} at t={self.time_s}")

        if action == Action.SWITCH:
            self.direction = 1 - self.direction
            self.red_remaining_s = self.config.all_red_s
            self.green_s = 0
            self.switches += 1

        start = self.time_s
        for _ in range(DECISION_S):
            self._tick()
        reward = -int(self.queue_history[start:self.time_s].sum())
        return self.observe(), reward, self.done

    def _tick(self):
        t = self.time_s
        for queue, count in zip(self.queues, self._arrivals[t]):
            queue.extend([t] * int(count))

        if self.red_remaining_s:
            self.red_remaining_s -= 1
        else:
            queue = self.queues[self.direction]
            if queue:
                self.waits_s.append(t - queue.popleft())
            self.green_s += 1

        # Each remaining vehicle waits through [t, t+1).
        self.queue_history[t] = len(self.queues[0]), len(self.queues[1])
        self.time_s += 1
