import csv
import json

import numpy as np
import pytest
import torch

from run_suite import launch, validate
from traffic.experiment import Experiment, METHODS, run_one, settings


@pytest.fixture
def config():
    cfg = settings()
    cfg.update(steps=80, log_interval=10, checkpoint_interval=20, evaluation_steps=40,
               seeds=[12], evaluation_seeds=[42, 43], window=5)
    cfg["replay"].update(short_steps=2, long_steps=8)
    cfg["agent"].update(learning_starts=5, capacity=17, batch_size=4, target_interval=7)
    return cfg


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("method", METHODS)
def test_resume_reproduces_uninterrupted_training(config, method, tmp_path):
    args = (config, "abrupt", method, 12, "cpu")
    continuous = Experiment(*args)
    continuous.advance(80)
    expected = continuous.snapshot()
    interrupted = Experiment(*args)
    interrupted.advance(40)  # immediately before the first changed arrivals
    file = tmp_path / "state.pt"
    torch.save(interrupted.snapshot(), file)
    restored = Experiment(*args)
    restored.restore(file)
    assert restored.env.time_s == 200
    assert len(restored.replay) == 17
    restored.advance(80)
    assert restored.updates == 75
    assert_equal(expected, restored.snapshot())
    assert continuous.evaluate() == restored.evaluate()


def test_identical_history_until_demand_changes(config):
    # Different future intensity AND different schedule, identical observed prefix.
    config["workloads"]["abrupt"]["rates"][0] = [0.325, 0.325]
    baseline = Experiment(config, "stationary", "adaptive", 12, "cpu")
    changed = Experiment(config, "abrupt", "adaptive", 12, "cpu")
    np.testing.assert_array_equal(baseline.trace[:200], changed.trace[:200])
    assert not np.array_equal(baseline.trace[200:], changed.trace[200:])
    for run in (baseline, changed):
        run.advance(40)
    assert baseline.history == changed.history
    assert_equal(baseline.replay.state_dict(), changed.replay.state_dict())
    assert_equal(baseline.agent.online.state_dict(), changed.agent.online.state_dict())


def test_paired_run_files_and_frozen_evaluation(config, tmp_path):
    rows = []
    for method in METHODS:
        args = config, tmp_path, "recurring", method, 12, "cpu"
        assert run_one(*args) == "finished"
        assert run_one(*args) == "complete"
        folder = tmp_path / "recurring" / method / "12"
        row = json.loads((folder / "result.json").read_text())
        rows.append(row)
        assert row["updates"] == 75
        assert row["training_s"] > 0 and row["peak_rss_mib"] > 0
        assert row["shifts"] == [16, 32, 48, 64]
        with (folder / "progress.csv").open() as f:
            progress = list(csv.DictReader(f))
        assert sum(int(r["delay_veh_s"]) for r in progress) == row["train"]["delay_veh_s"]
        assert sum(int(r[f"age_{k}"]) for r in progress for k in range(10)) == 75 * 4
        with (folder / "adaptation.csv").open() as f:
            events = list(csv.DictReader(f))
        assert len(events) == 4 * 5
        assert sum(int(r["delay_veh_s"]) for r in events) == row["train"]["post_delay_veh_s"]
        assert [r["seed"] for r in row["evaluation"]] == [42, 43]
        final = torch.load(folder / "policy.pt", weights_only=True)
        state = torch.load(folder / "resume.pt", weights_only=True)
        assert_equal(final["state_dict"], state["online"])
        assert [s["step"] for s in state["history"]] == list(range(10, 81, 10))
    assert len({r["arrival_sha256"] for r in rows}) == 1
    assert len({tuple(v["arrival_sha256"] for v in r["evaluation"]) for r in rows}) == 1


def test_config_and_resume_safety(config, tmp_path):
    validate(config)
    with pytest.raises(ValueError, match="disjoint"):
        validate(dict(config, evaluation_seeds=[12]))
    with pytest.raises(ValueError, match="multiple"):
        validate(dict(config, checkpoint_interval=11))
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="settings"):
        launch(config, tmp_path, "cpu", 1, ["abrupt"], METHODS)


def test_deadline_saves_and_continues_from_log_boundary(config, tmp_path, monkeypatch):
    # Check before setup, start timer, complete two log intervals, then pause.
    ticks = iter([0, 0, 1, 2, 2])
    args = config, tmp_path, "abrupt", "adaptive", 12, "cpu"
    with monkeypatch.context() as patch:
        patch.setattr("traffic.experiment.perf_counter", lambda: next(ticks))
        assert run_one(*args, deadline=2) == "paused"
    folder = tmp_path / "abrupt" / "adaptive" / "12"
    assert not (folder / "result.json").exists()
    assert torch.load(folder / "resume.pt", weights_only=True)["step"] == 20
    assert run_one(*args) == "finished"
    result = json.loads((folder / "result.json").read_text())
    assert result["training_s"] >= 2 and result["updates"] == 75
    run_one(config, tmp_path / "reference", "abrupt", "adaptive", 12, "cpu")
    reference = tmp_path / "reference" / "abrupt" / "adaptive" / "12"
    for name in ("progress.csv", "adaptation.csv"):
        assert (reference / name).read_bytes() == (folder / name).read_bytes()
