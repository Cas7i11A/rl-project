from copy import deepcopy

import numpy as np
import pytest
import torch

from run_branches import branch, calibrated_decay, evaluate
from traffic.experiment import Experiment, settings
from traffic.simulator import Intersection


def test_calibration():
    n, k = 20_000, 500
    decay = calibrated_decay(n, k, .5)
    weights = np.exp(-decay * np.arange(n) / (n - 1))
    assert weights[:k].sum() / weights.sum() == pytest.approx(.5)
    with pytest.raises(ValueError):
        calibrated_decay(n, k, .01)


@pytest.fixture
def initial():
    cfg = settings()
    cfg.update(steps=60, log_interval=10)
    cfg["agent"].update(capacity=30, batch_size=4, learning_starts=5, target_interval=10)
    cfg["replay"].update(short_steps=2, long_steps=10)
    run = Experiment(cfg, "abrupt", "uniform", 88, "cpu")
    run.advance(60)
    return run


def test_continuation_matches_one_trace(initial):
    suffix = np.random.default_rng(14).poisson([.45, .2], (100, 2))
    whole = Experiment(initial.config, "abrupt", "uniform", 88, "cpu")
    whole.trace = np.concatenate((initial.trace, suffix))
    whole.env = Intersection(whole.trace, whole.signal)
    with pytest.raises(ValueError):
        whole.env.extend(suffix)
    whole.advance(80)
    stats = branch(initial, suffix, "uniform", 10)
    assert stats["updates"] == 20 and stats["draws"] == 80
    assert initial.history == whole.history
    assert initial.env.waits_s == whole.env.waits_s
    np.testing.assert_array_equal(initial.env.queue_history, whole.env.queue_history)
    for model in ("online", "target"):
        for actual, expected in zip(getattr(initial.agent, model).parameters(),
                                    getattr(whole.agent, model).parameters()):
            assert torch.equal(actual, expected)


def test_freezing_and_evaluation(initial):
    suffix = np.random.default_rng(9).poisson([.45, .2], (100, 2))
    weights = deepcopy(initial.agent.online.state_dict())
    stats = branch(initial, suffix, "frozen", 10)
    assert stats["draws"] == stats["updates"] == 0
    assert stats["fresh_share"] is None
    score, probe = evaluate(initial, [suffix])
    again, _ = evaluate(initial, [suffix], probe)
    assert score == again and score["changed"] == 0
    for key, param in initial.agent.online.state_dict().items():
        assert torch.equal(param, weights[key])


def test_stronger_replay_pairs_draws_and_observed_counts(initial):
    suffix = np.tile([1, 0], (100, 1))
    other = deepcopy(initial)
    low = branch(initial, suffix, "adaptive", 30)
    high = branch(other, suffix, "adaptive_high", 30)
    assert high["shift"] == low["shift"]
    assert high["decay"] == pytest.approx(low["decay"] * 30/8)
    assert high["fresh"] > low["fresh"]
    assert high["draws"] == low["draws"]


@pytest.mark.parametrize("matched", [False, True])
def test_one_cell_per_condition_and_audit(initial, tmp_path, matched):
    import json

    import hashlib
    from analyze_branches import check_draws, collect, summarize
    from run_branches import ARMS, CONDITIONS, MATCHED_ARMS, run_cell

    source = tmp_path / "abrupt" / "uniform" / "88"
    source.mkdir(parents=True)
    torch.save(initial.snapshot(), source / "resume.pt")
    meta = dict(config=initial.config, design=dict(checkpoints=[88], arrival_seeds=[77],
                evaluation_seeds=[91], decisions=20, evaluation_decisions=40), high_decay=30)
    meta["snapshots"] = {"88": hashlib.sha256((source / "resume.pt").read_bytes()).hexdigest()}
    if matched:
        meta["matched_decay"] = 5
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    for condition in CONDITIONS:
        run_cell((tmp_path, tmp_path, meta, 88, 77, condition))
    trials = collect(tmp_path)
    group, contrasts = summarize(trials)
    check_draws(tmp_path, tmp_path, trials)
    assert len(group) == len(trials) == 2 * len(MATCHED_ARMS if matched else ARMS)
    assert sum(row["updates"] for row in trials) == (120 if matched else 200)
    control = "fixed_matched" if matched else "adaptive"
    pair = next(r for r in contrasts if r["arm"] == "adaptive_high" and r["control"] == control
                and r["metric"] == "delay" and r["condition"] == "reversal")
    delays = {r["arm"]: r["delay"] for r in trials if r["condition"] == "reversal"}
    assert pair["seed_88"] == pair["saving"] == delays[control] - delays["adaptive_high"]
    path = tmp_path / "reversal" / "88" / "77.json"
    cell = json.loads(path.read_text())
    cell["arrivals"] = "invalid"
    path.write_text(json.dumps(cell))
    with pytest.raises(ValueError, match="pairing"):
        collect(tmp_path)


def test_match_mean_new_share_and_preserve_sampling_stream(initial):
    n, k, target = 20_000, 500, .13351375
    decay = calibrated_decay(n, k, target, average=True)
    weights = np.exp(-decay * np.arange(n) / (n - 1))
    assert weights.cumsum()[:k].mean() / weights.sum() == pytest.approx(target)
    other = deepcopy(initial)
    suffix = np.random.default_rng(9).poisson([.45, .2], (100, 2))
    fixed = branch(initial, suffix, "fixed", 27)
    matched = branch(other, suffix, "fixed_matched", 27, matched=3)
    assert fixed == dict(matched, arm="fixed")
