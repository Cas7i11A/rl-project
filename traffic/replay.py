"""Uniform experience replay, independent of the learning algorithm."""

from dataclasses import dataclass
import random

import numpy as np


@dataclass(frozen=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float  # raw negative delay, in vehicle-seconds
    next_state: np.ndarray
    next_mask: tuple[bool, bool]
    terminated: bool
    truncated: bool
    timestamp_s: int  # simulation time at the start of the decision, across episodes


class UniformReplay:
    """Ring buffer with uniform batches drawn without replacement."""

    def __init__(self, capacity, seed):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self._items = []
        self._index = 0
        self._rng = random.Random(seed)

    def __len__(self):
        return len(self._items)

    def add(self, transition: Transition):
        if len(self) < self.capacity:
            self._items.append(transition)
        else:
            self._items[self._index] = transition
        self._index = (self._index + 1) % self.capacity

    def sample(self, batch_size):
        return self._rng.sample(self._items, batch_size)
