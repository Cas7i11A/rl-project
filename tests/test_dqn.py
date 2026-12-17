from dataclasses import replace

import numpy as np
import pytest
import torch

from traffic.dqn import DQN, DQNConfig, choose_action, encode, q_network, td_targets
from traffic.replay import Transition, UniformReplay
from traffic.simulator import Action, Observation, SignalConfig
from train_dqn import train


def sample_transition(i):
    return Transition(np.full(7, i, np.float32), Action.KEEP, -5, np.full(7, i+1, np.float32),
                      (True, False), terminated=False, truncated=False, timestamp_s=5*i)


def test_ring_eviction_timestamps_and_uniform_batches():
    a, b = UniformReplay(4, 7), UniformReplay(4, 7)
    with pytest.raises(ValueError):
        a.sample(1)
    for i in range(11):
        for replay in (a, b):
            replay.add(sample_transition(i))
    assert len(a) == 4
    counts = {t: 0 for t in (35, 40, 45, 50)}
    for _ in range(1000):
        times = [t.timestamp_s for t in a.sample(2)]
        assert times == [t.timestamp_s for t in b.sample(2)]
        assert times[0] != times[1]
        for t in times:
            counts[t] += 1
    assert all(430 < n < 570 for n in counts.values())


def test_fixed_observation_scales_are_phase_relative_and_unclipped():
    obs = Observation((30, 10), 1, 30, 0, (0.8, 0.2), (True, True))
    x = encode(obs, DQNConfig())
    assert x.dtype == np.float32
    np.testing.assert_allclose(x, [0.5, 1.5, 0.2, 0.8, 0.5, 0, 1])
    np.testing.assert_array_equal(encode(replace(obs, action_mask=(False, False)), DQNConfig()), x)


def test_network_and_masked_greedy_and_exploration():
    net = q_network(DQNConfig())
    assert [(m.in_features, m.out_features) for m in net if isinstance(m, torch.nn.Linear)] == [
        (7, 64), (64, 64), (64, 2)]
    state = np.zeros(7, np.float32)
    with torch.no_grad():
        net[-1].weight.zero_()
        net[-1].bias.copy_(torch.tensor([-10., 100.]))
    rng = np.random.default_rng(0)
    assert choose_action(net, state, (True, True)) == Action.SWITCH
    for epsilon in (0, 0.5, 1):
        for _ in range(10):
            assert choose_action(net, state, (True, False), epsilon, rng) == Action.KEEP
            assert choose_action(net, state, (False, True), epsilon, rng) == Action.SWITCH
    assert {choose_action(net, state, (True, True), 1, rng) for _ in range(50)} == set(Action)
    with pytest.raises(ValueError):
        choose_action(net, state, (False, False))


def test_targets_ignore_illegal_high_q_and_terminal_empty_mask():
    q = torch.tensor([[99., -2.], [-4., -3.], [20., 10.]], requires_grad=True)
    masks = torch.tensor([[False, True], [True, True], [False, False]])
    done = torch.tensor([False, False, True])
    y = td_targets(torch.tensor([-1., -2., -3.]), q, masks, done, 0.5)
    assert not y.requires_grad
    torch.testing.assert_close(y, torch.tensor([-2., -3.5, -3.]))
    with pytest.raises(ValueError, match="legal"):
        td_targets(torch.zeros(3), q, masks, torch.zeros_like(done), 0.99)


def test_update_bootstraps_truncated_only_and_scales_reward():
    agent = DQN(DQNConfig(gamma=0.5, reward_divisor=5, target_interval=10))
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.target[-1].weight.zero_()
        agent.target[-1].bias.copy_(torch.tensor([-4., 99.]))
    truncated = replace(sample_transition(0), truncated=True)
    terminal = replace(sample_transition(1), terminated=True, next_mask=(False, False))
    # Targets -1 + 0.5*(-4) and -1 against zero. Huber losses 2.5 and 0.5.
    assert agent.update([truncated, terminal], 1) == pytest.approx(1.5)


def test_target_starts_equal_stays_frozen_and_copies_after_update():
    agent = DQN(DQNConfig(target_interval=2))
    before = [p.detach().clone() for p in agent.online.parameters()]
    for expected, target in zip(before, agent.target.parameters()):
        assert torch.equal(expected, target) and not target.requires_grad
    batch = [replace(sample_transition(0), reward=-500)]
    agent.update(batch, 1)
    assert any(not torch.equal(p, q) for p, q in zip(before, agent.online.parameters()))
    for expected, target in zip(before, agent.target.parameters()):
        assert torch.equal(expected, target) and target.grad is None
    agent.update(batch, 2)
    for online, target in zip(agent.online.parameters(), agent.target.parameters()):
        assert torch.equal(online, target) and online.data_ptr() != target.data_ptr()


def test_training_truncates_without_reset_leak_or_missing_forced_mask():
    class RecordingReplay(UniformReplay):
        def add(self, transition):
            records.append(transition)
            super().add(transition)

        def sample(self, batch_size):
            sample_calls.append(batch_size)
            return super().sample(batch_size)

    records, sample_calls = [], []
    config = {"train_seed": 10, "train_steps": 5, "episode_s": 10, "cpu_threads": 1,
              "agent": {"batch_size": 2, "learning_starts": 2}}
    _, episodes, losses, speed = train(config, SignalConfig(max_green_s=10, all_red_s=0),
                                       [0, 1], replay_factory=RecordingReplay)
    assert [r.timestamp_s for r in records] == [0, 5, 10, 15, 20]
    assert [r.truncated for r in records] == [False, True, False, True, True]
    assert not any(r.terminated for r in records)
    assert records[1].next_mask == (False, True)
    assert records[1].next_state[4] == pytest.approx(10 / 60)
    assert records[2].state[4] == 0 and records[-1].next_mask == (True, False)
    assert sample_calls == [2, 2, 2]
    assert [r["step"] for r in losses] == [3, 4, 5]
    assert speed["updates"] == 3
    assert all(e["episode_reward"] == -e["delay_veh_s"] for e in episodes)
