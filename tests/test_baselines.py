import numpy as np
import pytest

from traffic.controllers import fixed_time, max_queue
from traffic.demand import demand_rates, generate_arrivals
from traffic.evaluation import metrics, run_episode
from traffic.simulator import Action, Intersection, SignalConfig


def test_demand_schedules():
    a, b = [0.5, 0.1], [0.15, 0.6]
    np.testing.assert_array_equal(demand_rates("stationary", 5, [a]), [a] * 5)
    np.testing.assert_array_equal(demand_rates("abrupt", 5, [a, b], shift_s=2), [a, a, b, b, b])
    recurring = demand_rates("recurring", 6, [a, b], period_s=4)
    np.testing.assert_array_equal(recurring, [a, a, b, b, a, a])


@pytest.mark.parametrize("kind,settings", [
    ("stationary", {"rates": [[0.4, 0.3]]}),
    ("abrupt", {"rates": [[0.6, 0.1], [0.2, 0.7]], "shift_s": 77}),
    ("recurring", {"rates": [[0.6, 0.1], [0.2, 0.7]], "period_s": 60}),
])
def test_seed_and_shared_trace(kind, settings):
    trace = generate_arrivals(kind, 200, seed=7, **settings)
    expected = generate_arrivals(kind, 200, seed=7, **settings)
    assert not np.array_equal(trace, generate_arrivals(kind, 200, seed=8, **settings))
    for controller in (fixed_time, max_queue):
        first = run_episode(trace, SignalConfig(), controller)
        second = run_episode(expected, SignalConfig(), controller)
        np.testing.assert_array_equal(first.queue_history, second.queue_history)
        assert metrics(first) == metrics(second)
        assert len(first.waits_s) + sum(map(len, first.queues)) == expected.sum()
    np.testing.assert_array_equal(trace, expected)


@pytest.mark.parametrize("controller", [fixed_time, max_queue])
def test_conservation_and_delay_identity(controller):
    trace = generate_arrivals("stationary", 500, seed=42, rates=[[0.57, 0.49]])
    env = Intersection(trace)
    total_reward = 0
    obs = env.observe()
    while not env.done:
        action = controller(obs)
        assert obs.action_mask[action]
        obs, reward, _ = env.step(action)
        total_reward += reward
        assert len(env.waits_s) + sum(obs.queues) == trace[:env.time_s].sum()
        assert obs.green_s <= env.config.max_green_s

    departures = trace - np.diff(env.queue_history, axis=0, prepend=[[0, 0]])
    assert (departures >= 0).all()
    assert (departures.sum(axis=1) <= 1).all()
    unfinished = sum(env.time_s - t for queue in env.queues for t in queue)
    assert -total_reward == sum(env.waits_s) + unfinished == metrics(env)["delay_veh_s"]


@pytest.mark.parametrize("controller", [fixed_time, max_queue])
def test_controllers_obey_mask_when_they_prefer_to_keep(controller):
    env = Intersection(np.zeros((25, 2), int), SignalConfig(max_green_s=15))
    for _ in range(3):
        assert controller(env.observe()) == Action.KEEP
        env.step(Action.KEEP)
    assert controller(env.observe()) == Action.SWITCH


def test_max_queue_prefers_longer_queue_when_legal():
    trace = np.zeros((15, 2), int)
    trace[0, 1] = 4
    env = Intersection(trace)
    env.step(Action.KEEP)
    assert max_queue(env.observe()) == Action.KEEP
    env.step(Action.KEEP)
    assert max_queue(env.observe()) == Action.SWITCH
    assert fixed_time(env.observe()) == Action.KEEP


def test_default_fixed_time_switches_every_30_seconds():
    env = Intersection(np.zeros((100, 2), int))
    switches = []
    while not env.done:
        action = fixed_time(env.observe())
        if action == Action.SWITCH:
            switches.append(env.time_s)
        env.step(action)
    assert switches == [30, 60, 90]


def test_metrics_include_remaining_delay_but_only_completed_waits():
    trace = np.zeros((5, 2), int)
    trace[0] = [3, 1]
    env = run_episode(trace, SignalConfig(), fixed_time)
    assert metrics(env) == pytest.approx({
        "avg_queue_veh": 1.6, "delay_veh_s": 8, "avg_wait_s": 1, "p95_wait_s": 1.9,
        "throughput_veh": 3, "throughput_veh_h": 2160, "switches": 0,
        "switches_h": 0, "unserved_veh": 1,
    })


def test_no_departures_have_undefined_wait_statistics():
    trace = np.zeros((5, 2), int)
    trace[1, 1] = 2
    summary = metrics(run_episode(trace, SignalConfig(), max_queue))
    assert summary["avg_wait_s"] is None and summary["p95_wait_s"] is None
    assert summary["delay_veh_s"] == 8 and summary["unserved_veh"] == 2
