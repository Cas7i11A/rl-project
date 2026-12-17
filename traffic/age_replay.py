"""Uniform and exponential-age replay with a causal arrival-rate detector."""

from dataclasses import asdict, dataclass
from math import expm1, isfinite

import numpy as np
import torch

from .replay import Transition
from .simulator import DECISION_S


@dataclass(frozen=True)
class ReplayConfig:
    short_steps: int = 60
    long_steps: int = 600
    fixed_decay: float = 3.0
    min_decay: float = 0.0
    max_decay: float = 8.0
    noise_floor: float = 0.10
    shift_scale: float = 0.6

    def __post_init__(self):
        if (type(self.short_steps) is not int or type(self.long_steps) is not int
                or not 0 < self.short_steps < self.long_steps):
            raise ValueError("Require positive integer windows with short_steps < long_steps")
        for value in (self.fixed_decay, self.min_decay, self.max_decay,
                      self.noise_floor, self.shift_scale):
            if not isfinite(value) or value < 0:
                raise ValueError("Replay parameters must be finite and nonnegative")
        if self.min_decay > self.max_decay or self.shift_scale == 0:
            raise ValueError("Require min_decay <= max_decay and shift_scale > 0")


class AgeReplay:
    """A ring of equally spaced decisions. All methods sample with replacement."""

    def __init__(self, capacity, seed, method, config):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        if method not in ("uniform", "fixed", "adaptive"):
            raise ValueError(f"Unknown replay method {method}")
        self.capacity = capacity
        self.method = method
        self.cfg = ReplayConfig(**config)
        self._rng = np.random.default_rng(seed)
        self._written = 0
        self._data = {
            "state": np.zeros((capacity, 7), np.float32),
            "action": np.zeros(capacity, np.int64),
            "reward": np.zeros(capacity, np.float32),
            "next_state": np.zeros((capacity, 7), np.float32),
            "next_mask": np.zeros((capacity, 2), bool),
            "terminated": np.zeros(capacity, bool),
            "truncated": np.zeros(capacity, bool),
            "timestamp_s": np.zeros(capacity, np.int64),
        }
        self._observed = 0
        self._counts = np.zeros((self.cfg.long_steps, 2), np.int64)
        self._short_sum = np.zeros(2, np.int64)
        self._long_sum = np.zeros(2, np.int64)
        self.shift = 0.0
        self.decay = self._decay()

    def __len__(self):
        return min(self._written, self.capacity)

    def _decay(self):
        if self.method == "uniform":
            return 0.0
        cfg = self.cfg
        if self.method == "fixed":
            return cfg.fixed_decay
        fraction = min(1.0, max(0.0, (self.shift - cfg.noise_floor) / cfg.shift_scale))
        return cfg.min_decay + fraction * (cfg.max_decay - cfg.min_decay)

    def observe(self, counts):
        """Consume just the past decision's realized NS and EW arrival counts."""
        counts = np.asarray(counts)
        if (counts.shape != (2,) or not np.issubdtype(counts.dtype, np.integer)
                or (counts < 0).any()):
            raise ValueError("Expected two nonnegative integer arrival counts")
        counts = counts.astype(np.int64, copy=False)
        short_steps, long_steps = self.cfg.short_steps, self.cfg.long_steps
        i = self._observed % long_steps
        # The zero-initialized ring also handles partially filled windows.
        self._short_sum += counts - self._counts[(i - short_steps) % long_steps]
        self._long_sum += counts - self._counts[i]
        self._counts[i] = counts
        self._observed += 1
        short = self._short_sum / (DECISION_S * min(self._observed, short_steps))
        long = self._long_sum / (DECISION_S * min(self._observed, long_steps))
        self.shift = float(np.abs(short - long).sum() / max(long.sum(), 1e-12))
        self.decay = self._decay()

    def add(self, transition: Transition):
        i = self._written % self.capacity
        for field, column in self._data.items():
            column[i] = getattr(transition, field)
        self._written += 1

    def sample(self, batch_size):
        """Invert the finite geometric CDF directly in O(batch_size) time."""
        n = len(self)
        if n == 0 or batch_size < 1:
            raise ValueError("Sampling requires a nonempty buffer and positive batch size")
        span = max(1, n - 1)
        u = self._rng.random(batch_size)
        alpha = self.decay / span
        if n == 1 or alpha == 0:
            ranks = (u * n).astype(np.int64)
        else:
            # P(rank < k) = (1 - exp(-alpha*k)) / (1 - exp(-alpha*n)).
            ranks = (-np.log1p(u * expm1(-alpha * n)) / alpha).astype(np.int64)
            np.minimum(ranks, n - 1, out=ranks)
        indices = (self._written - 1 - ranks) % self.capacity
        batch = {field: column[indices] for field, column in self._data.items()}
        batch["age"] = ranks / span
        return batch

    def state_dict(self):
        """Portable snapshot of initialized storage, detector and random stream."""
        return {
            "method": self.method, "capacity": self.capacity, "config": asdict(self.cfg),
            "written": self._written, "observed": self._observed,
            "data": {k: torch.from_numpy(v[:len(self)].copy()) for k, v in self._data.items()},
            "counts": torch.from_numpy(self._counts.copy()),
            "short_sum": torch.from_numpy(self._short_sum.copy()),
            "long_sum": torch.from_numpy(self._long_sum.copy()),
            "shift": self.shift, "rng": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state):
        if (self.method != state["method"] or self.capacity != state["capacity"]
                or asdict(self.cfg) != state["config"]):
            raise ValueError("Checkpoint replay configuration differs")
        self._written = state["written"]
        self._observed = state["observed"]
        for k, column in self._data.items():
            column[:len(self)] = state["data"][k].cpu().numpy()
        self._counts[:] = state["counts"].cpu().numpy()
        self._short_sum[:] = state["short_sum"].cpu().numpy()
        self._long_sum[:] = state["long_sum"].cpu().numpy()
        self.shift = state["shift"]
        self.decay = self._decay()
        self._rng.bit_generator.state = state["rng"]
