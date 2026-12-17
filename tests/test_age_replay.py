import io

import numpy as np
import pytest
import torch

from traffic.age_replay import AgeReplay
from traffic.replay import Transition
from traffic.simulator import DECISION_S


def transition(i):
    return Transition(np.full(7, i, np.float32), i % 2, -i, np.full(7, i + 1, np.float32),
                      (True, False), False, i == 7, i * DECISION_S)


@pytest.mark.parametrize("method,decay", [("uniform", 0), ("fixed", 3), ("adaptive", 8)])
def test_matches_discrete_exponential_probabilities(method, decay):
    replay = AgeReplay(20, 13, method, {"short_steps": 1, "long_steps": 2})
    for i in range(5):
        replay.add(transition(i))
    replay.observe([3, 0])
    replay.observe([0, 3])
    assert replay.decay == decay
    batch = replay.sample(60_000)
    ranks = 4 - batch["timestamp_s"] // DECISION_S
    expected = np.exp(-decay * np.arange(5) / 4)
    np.testing.assert_allclose(np.bincount(ranks, minlength=5) / len(ranks),
                               expected / expected.sum(), atol=0.006)


@pytest.mark.parametrize("capacity,written", [(1, 3), (10, 1), (10, 3), (5, 5), (5, 18)])
def test_newest_and_oldest_indices_during_fill_and_wrap(capacity, written):
    replay = AgeReplay(capacity, 7, "uniform", {})
    with pytest.raises(ValueError):
        replay.sample(1)
    for i in range(written):
        replay.add(transition(i))
    n = min(written, capacity)
    assert len(replay) == n
    batch = replay.sample(256)
    indices = batch["timestamp_s"] // DECISION_S
    assert set(indices) == set(range(written - n, written))
    np.testing.assert_array_equal(batch["age"], (written - 1 - indices) / max(1, n - 1))
    np.testing.assert_array_equal(batch["state"][:, 0], indices)
    np.testing.assert_array_equal(batch["next_state"][:, 0], indices + 1)
    np.testing.assert_array_equal(batch["action"], indices % 2)
    np.testing.assert_array_equal(batch["reward"], -indices)
    np.testing.assert_array_equal(batch["truncated"], indices == 7)
    assert batch["next_mask"][:, 0].all() and not batch["next_mask"][:, 1].any()


def test_adaptive_decay_detects_direction_reversal_and_returns_to_baseline():
    replay = AgeReplay(4, 1, "adaptive", {"short_steps": 2, "long_steps": 4,
                                         "min_decay": 1.0, "max_decay": 7.0})
    replay.observe([0, 0])
    assert replay.shift == 0 and replay.decay == 1
    for _ in range(4):
        replay.observe([4, 0])
    assert replay.shift == 0 and replay.decay == 1
    replay.observe([0, 4])
    # Counts per decision average (2,2) vs (3,1). L1 discrepancy 2/4.
    assert replay.shift == pytest.approx(0.5)
    assert replay.decay == pytest.approx(1 + 6 * (0.5 - 0.1) / 0.6)
    replay.observe([0, 4])
    assert replay.shift == 1 and replay.decay == 7
    for _ in range(2):
        replay.observe([0, 4])
    assert replay.shift == 0 and replay.decay == 1


def test_observed_prefix_alone_controls_sampling():
    a = np.random.default_rng(1).poisson(2, size=(14, 2))
    b = a.copy()
    b[10:] += 50

    def run(counts):
        replay = AgeReplay(32, 12, "adaptive", {"short_steps": 2, "long_steps": 6})
        history = []
        for i, count in enumerate(counts):
            replay.observe(count)
            replay.add(transition(i))
            history.append((replay.shift, replay.decay, replay.sample(16)["age"].tolist()))
        return history

    x, y = run(a), run(b)
    assert x[:10] == y[:10] and x[10:] != y[10:]
    with pytest.raises(ValueError):
        AgeReplay(32, 12, "adaptive", {}).observe(a)


@pytest.mark.parametrize("written", [3, 13])
def test_checkpoint_restores_detector_ring_and_random_stream(written):
    cfg = {"short_steps": 2, "long_steps": 5}
    replay = AgeReplay(6, 8, "adaptive", cfg)
    for i in range(written):
        replay.observe([i, i % 3])
        replay.add(transition(i))
        replay.sample(2)
    stream = io.BytesIO()
    torch.save(replay.state_dict(), stream)
    stream.seek(0)
    restored = AgeReplay(6, 1000, "adaptive", cfg)
    restored.load_state_dict(torch.load(stream, weights_only=True))
    for i in range(written, written + 7):
        assert (replay.shift, replay.decay) == (restored.shift, restored.decay)
        expected, actual = replay.sample(16), restored.sample(16)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])
        for buffer in (replay, restored):
            buffer.observe([0, i])
            buffer.add(transition(i))


@pytest.mark.parametrize("cfg", [{"short_steps": 2, "long_steps": 2}, {"fixed_decay": -1},
                                 {"shift_scale": 0}, {"max_decay": np.inf}])
def test_invalid_replay_parameters(cfg):
    with pytest.raises(ValueError):
        AgeReplay(10, 1, "adaptive", cfg)
