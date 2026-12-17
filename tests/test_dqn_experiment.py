import csv
import json

import pytest
import torch

from evaluate_dqn import evaluate
from traffic.dqn import DQNConfig, choose_action
from train_dqn import run


def test_exploration_schedule_and_positive_scales():
    cfg = DQNConfig()
    assert cfg.epsilon(0) == 1
    assert cfg.epsilon(4000) == pytest.approx(0.525)
    assert cfg.epsilon(8000) == cfg.epsilon(9000) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        DQNConfig(reward_divisor=0)


def test_repeatable_training_and_frozen_paired_evaluation(tmp_path, monkeypatch):
    config = {
        "train_seed": 15, "train_steps": 30, "episode_s": 50,
        "cpu_threads": 1, "evaluation_seeds": [101, 102],
        "agent": {"learning_starts": 4, "batch_size": 4, "target_interval": 5},
        "scenarios": {"balanced": [0.375, 0.375]},
    }
    simulation = {"signal": {}, "duration_s": 100, "fixed_green_s": 28}
    first, second = tmp_path / "first", tmp_path / "second"
    for directory in (first, second):
        run(config, simulation, directory)
    assert (first / "balanced_loss.csv").read_bytes() == (second / "balanced_loss.csv").read_bytes()
    expected = torch.load(first / "balanced.pt", weights_only=True)["state_dict"]
    actual = torch.load(second / "balanced.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(expected[k], actual[k]) for k in expected)

    def disallow_update(*args, **kwargs):
        pytest.fail("Evaluation must not update parameters")

    def check_policy(network, state, mask, epsilon, rng=None):
        assert epsilon == 0 and not network.training and not torch.is_grad_enabled()
        assert not any(p.requires_grad for p in network.parameters())
        return choose_action(network, state, mask, epsilon, rng)

    monkeypatch.setattr("evaluate_dqn.choose_action", check_policy)
    monkeypatch.setattr(torch.optim.Adam, "step", disallow_update)
    monkeypatch.setattr("traffic.dqn.DQN.update", disallow_update)
    with pytest.raises(ValueError, match="overlap"):
        evaluate(first, first, seeds=[17])
    for directory in (first, second):
        evaluate(directory, directory)
    assert (first / "evaluation.csv").read_bytes() == (second / "evaluation.csv").read_bytes()
    with (first / "evaluation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    for seed in config["evaluation_seeds"]:
        paired = [r for r in rows if int(r["seed"]) == seed]
        assert {r["controller"] for r in paired} == {"Fixed-Time", "Max-Queue", "DQN"}
        assert len({r["arrival_sha256"] for r in paired}) == 1
        for r in paired:
            assert int(r["episode_reward"]) == -int(r["delay_veh_s"])
            assert int(r["throughput_veh"]) + int(r["unserved_veh"]) == int(r["arrivals_veh"])
    assert json.loads((first / "evaluation.json").read_text())["seeds"] == [101, 102]
