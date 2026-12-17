import numpy as np
import pytest

from traffic.controllers import fixed_time
from traffic.evaluation import metrics, run_episode
from traffic.simulator import SignalConfig
from traffic.workloads import make_trace, measure


@pytest.mark.parametrize("name,changes,boundaries", [
    ("stationary", [], []),
    ("abrupt", [0.4], [8]),
    ("recurring", [0.1, 0.3, 0.65], [2, 6, 13]),
    ("surge", [0.3, 0.8], [6, 16]),
])
def test_seeded_piecewise_poisson(name, changes, boundaries):
    rates = [[0.2, 0.1], [0.45, 0.5]] if changes else [[0.2, 0.1]]
    spec = {"rates": rates, "changes": changes}
    trace, shifts = make_trace(name, 20, 17, spec)
    assert shifts == boundaries
    assert trace.shape == (100, 2)
    assert np.issubdtype(trace.dtype, np.integer)
    regimes = np.searchsorted(boundaries, np.arange(100) // 5, side="right") % 2
    expected = np.random.default_rng(17).poisson(np.array(rates)[regimes])
    np.testing.assert_array_equal(trace, expected)
    np.testing.assert_array_equal(trace, make_trace(name, 20, 17, spec)[0])
    assert not np.array_equal(trace, make_trace(name, 20, 18, spec)[0])


def test_future_schedule_does_not_change_prefix():
    spec = {"rates": [[0.5, 0.2], [0.2, 0.5]], "changes": [0.5]}
    first, _ = make_trace("abrupt", 100, 123, spec)
    other, _ = make_trace("surge", 100, 123, {
        "rates": [[0.5, 0.2], [0.7, 0.7]], "changes": [0.6, 0.8]})
    np.testing.assert_array_equal(first[:250], other[:250])
    assert not np.array_equal(first[250:], other[250:])


@pytest.mark.parametrize("name,changes", [
    ("stationary", [0.5]), ("abrupt", [0]), ("recurring", [0.5]),
    ("surge", [0.2, 0.21]), ("surge", [0.7, 0.2]), ("surge", [0.2, 1]),
])
def test_reject_invalid_or_colliding_changes(name, changes):
    with pytest.raises(ValueError):
        make_trace(name, 10, 42, {"rates": [[0, 0], [1, 1]], "changes": changes})


def test_measured_windows_stop_at_next_shift_and_end_without_reset():
    trace = np.zeros((30, 2), dtype=int)
    trace[0, 0] = 24
    trace[20, 1] = 2
    env = run_episode(trace, SignalConfig(), fixed_time)
    summary, rows = measure(env, [1, 3], window=4)
    assert metrics(env).items() <= summary.items()
    assert [row["shift_step"] for row in rows] == [1, 1, 3, 3, 3]
    assert [row["offset"] for row in rows] == [0, 1, 0, 1, 2]
    assert [row["delay_veh_s"] for row in rows] == [80, 55, 30, 16, 10]
    assert [row["queue"] for row in rows] == [16, 11, 6, 3.2, 2]
    assert summary["post_delay_veh_s"] == 191
    assert summary["post_avg_queue"] == 191 / 25
    assert summary["adaptation_delta"] == (5 + 4) / 2


def test_undefined_recovery_and_no_shift_metrics():
    env = run_episode(np.zeros((15, 2), int), SignalConfig(), fixed_time)
    summary, rows = measure(env, [], window=3)
    assert not rows
    assert summary["post_delay_veh_s"] is None
    assert summary["post_avg_queue"] is None
    assert summary["adaptation_delta"] is None
    summary, rows = measure(env, [1], window=1)
    assert len(rows) == 1 and summary["post_delay_veh_s"] == 0
    assert summary["adaptation_delta"] is None
