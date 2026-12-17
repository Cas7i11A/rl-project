import numpy as np
import pytest

from traffic.simulator import Action, Intersection, SignalConfig


def test_fifo_transitions_reward_and_end():
    arrivals = np.array([[3, 1], [1, 0], [0, 1], [0, 0], [0, 0]])
    env = Intersection(arrivals)
    obs, reward, done = env.step(Action.KEEP)
    np.testing.assert_array_equal(env.queue_history, [[2, 1], [2, 1], [1, 2], [0, 2], [0, 2]])
    assert env.waits_s == [0, 1, 2, 2]
    assert list(env.queues[1]) == [0, 2]
    assert obs.queues == (0, 2)
    assert reward == -(3 + 3 + 3 + 2 + 2)
    assert done and obs.action_mask == (False, False)
    with pytest.raises(RuntimeError):
        env.step(Action.KEEP)


def test_mask_blocks_early_switch_and_forces_maximum():
    env = Intersection(np.zeros((30, 2), int), SignalConfig(max_green_s=15))
    assert env.action_mask == (True, False)
    env.step(Action.KEEP)
    with pytest.raises(ValueError, match="Illegal action"):
        env.step(Action.SWITCH)
    assert env.time_s == 5 and env.switches == 0
    env.step(Action.KEEP)
    assert env.action_mask == (True, True)
    env.step(Action.KEEP)
    assert env.action_mask == (False, True)
    with pytest.raises(ValueError, match="Illegal action"):
        env.step(Action.KEEP)
    assert env.time_s == 15
    env.step(Action.SWITCH)
    assert env.green_s == 3 and env.switches == 1


def test_clearance_and_green_offset():
    trace = np.zeros((35, 2), int)
    trace[10] = [1, 5]
    env = Intersection(trace, SignalConfig(max_green_s=15))
    env.step(Action.KEEP)
    env.step(Action.KEEP)
    obs, reward, _ = env.step(Action.SWITCH)
    np.testing.assert_array_equal(env.queue_history[10:15], [[1, 5], [1, 5], [1, 4], [1, 3], [1, 2]])
    assert reward == -24
    assert env.waits_s == [2, 3, 4]
    assert obs.direction == 1 and obs.green_s == 3 and obs.red_remaining_s == 0
    env.step(Action.KEEP)
    assert env.green_s == 8 and env.action_mask == (True, False)
    env.step(Action.KEEP)
    # Waiting until the next decision would give 18 green seconds, above 15.
    assert env.green_s == 13 and env.action_mask == (False, True)
    obs, _, _ = env.step(Action.SWITCH)
    assert obs.direction == 0 and env.waits_s[-1] == 27 - 10


@pytest.mark.parametrize("clearance", [0, 5, 7, 12])
def test_clearance_across_decision_boundaries(clearance):
    trace = np.zeros((40, 2), int)
    trace[0, 1] = 1
    env = Intersection(trace, SignalConfig(all_red_s=clearance))
    env.step(Action.KEEP)
    env.step(Action.KEEP)
    env.step(Action.SWITCH)
    while not env.done:
        if env.red_remaining_s:
            assert env.action_mask == (True, False)
            assert not env.waits_s
        env.step(Action.KEEP)
    assert env.waits_s == [10 + clearance]


def test_reject_unreachable_green_limits():
    # t=10 is legal initially, but green after 2s of clearance is 8 or 13.
    with pytest.raises(ValueError, match="decision grid"):
        SignalConfig(min_green_s=10, max_green_s=12, all_red_s=2)


def test_observation_uses_only_past_window():
    a = np.zeros((15, 2), int)
    a[0] = [1, 4]
    a[4] = [2, 0]
    a[9] = [0, 3]
    b = a.copy()
    b[10:] = 100
    first, second = [Intersection(trace, SignalConfig(arrival_window_s=6)) for trace in (a, b)]
    assert first.observe().arrival_rates == (0, 0)
    for expected in [(3 / 5, 4 / 5), (2 / 6, 3 / 6)]:
        obs, _, _ = first.step(Action.KEEP)
        assert obs == second.step(Action.KEEP)[0]
        assert obs.arrival_rates == pytest.approx(expected)


@pytest.mark.parametrize("trace", [
    np.zeros((6, 2), int), np.zeros((5, 3), int), -np.ones((5, 2), int), np.ones((5, 2)) * 0.5,
])
def test_invalid_trace(trace):
    with pytest.raises(ValueError):
        Intersection(trace)
