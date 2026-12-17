import csv
import json

import numpy as np
import pytest
import torch

from evaluate_learning import evaluate, policy, rollout
from run_learning import train_seed
from traffic.controllers import max_queue
from traffic.experiment import Experiment, settings
from traffic.simulator import SignalConfig


def test_replay_display_and_scoring():
    trace = np.random.default_rng(123).poisson([.3, .45], (500, 2))
    scores, rows = rollout(trace, SignalConfig(), lambda obs: (max_queue(obs), None), True)
    assert len(rows) == 100
    assert rows[0]["q"] == (0, 0)
    assert all(r["legal"][r["action"]] for r in rows)
    assert all(a["after"] == b["q"] for a, b in zip(rows, rows[1:]))
    assert scores["delay_veh_s"] == -sum(r["reward"] for r in rows) == rows[-1]["delay"]
    assert scores["throughput_veh"] == rows[-1]["served"]


def test_learning_snapshots_match_training_and_pair_all_policies(tmp_path):
    cfg = settings()
    cfg.update(seeds=[111], steps=40, checkpoints=[0, 10, 40], log_interval=10,
               evaluation_steps=20, evaluation_seeds=[901, 902])
    cfg["agent"].update(learning_starts=5, capacity=19, batch_size=4, target_interval=10)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(config=cfg)))
    train_seed((tmp_path, cfg, 111))
    ref = Experiment(cfg, "recurring", "uniform", 111, "cpu")
    ref.advance(40)
    path = tmp_path / "111" / "40.pt"
    ck = torch.load(path, weights_only=True)
    assert ck["updates"] == 35
    assert all(torch.equal(t, ck["state_dict"][k]) for k, t in ref.agent.online.state_dict().items())
    with pytest.raises(ValueError, match="mismatch"):
        policy(path, cfg, 111, 10)
    demo = evaluate(tmp_path)
    assert demo == evaluate(tmp_path)
    assert len(demo["controllers"]) == 5
    with (tmp_path / "episodes.csv").open() as f:
        episodes = list(csv.DictReader(f))
    for seed in cfg["evaluation_seeds"]:
        runs = [r for r in episodes if int(r["test"]) == seed]
        assert len(runs) == 5 and len({r["arrivals"] for r in runs}) == 1
    for row in demo["controllers"]["DQN 40"]:
        legal = [i for i in (0, 1) if row["legal"][i]]
        assert row["action"] == max(legal, key=row["values"].__getitem__)


def test_report_checks_every_trace_and_decision(tmp_path):
    from learning_report import summarize, viewer
    cfg = settings()
    cfg.update(seeds=[17], steps=30, checkpoints=[0, 30], log_interval=10,
               evaluation_steps=40, evaluation_seeds=[82])
    cfg["agent"].update(learning_starts=5, capacity=19, batch_size=4)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(config=cfg)))
    train_seed((tmp_path, cfg, 17))
    demo = evaluate(tmp_path)
    _, seeds, rows = summarize(tmp_path)
    assert len(rows) == 4 and [r["step"] for r in seeds] == [0, 30]
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(demo))
    viewer(tmp_path, tmp_path, rows)
    text = (tmp_path / "signal-demo.html").read_text()
    assert "__RECORDS__" not in text and "DQN 30" in text
    demo["controllers"]["DQN 30"][5]["served"] += 1
    path.write_text(json.dumps(demo))
    with pytest.raises(ValueError, match="Inconsistent decision"):
        viewer(tmp_path, tmp_path, rows)
