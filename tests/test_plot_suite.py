import csv
import json

import pytest

from plot_suite import paired_runs, report, summarize


def _run(method, seed, workload="abrupt"):
    return dict(workload=workload, method=method, seed=seed,
                arrival_sha256=f"training-{seed}",
                evaluation=[dict(seed=s, arrival_sha256=f"evaluation-{s}") for s in (11, 12)])


def test_pairing_uses_seed_intersection_per_workload_and_all_single_method_runs():
    runs = [_run("uniform", 1), _run("fixed", 1), _run("adaptive", 1),
            _run("uniform", 2), _run("fixed", 2), _run("adaptive", 3, "surge")]
    runs[1]["evaluation"].reverse()
    with pytest.warns(UserWarning, match="abrupt omits unpaired training seed 2"):
        assert paired_runs(runs) == [*runs[:3], runs[-1]]


@pytest.mark.parametrize("change", ["training", "held_out", "seed", "duplicate", "missing"])
def test_pairing_rejects_mismatched_arrival_data(change):
    run = _run("fixed", 1)
    if change == "training":
        run["arrival_sha256"] = "different"
    elif change == "held_out":
        run["evaluation"][0]["arrival_sha256"] = "different"
    elif change == "seed":
        run["evaluation"][0]["seed"] = 99
    elif change == "duplicate":
        run["evaluation"].append(run["evaluation"][0])
    else:
        del run["arrival_sha256"]
    with pytest.raises(ValueError, match="training seed 1"):
        paired_runs([run, _run("uniform", 1)])


def test_report_with_no_matching_training_seeds_leaves_empty_summary(tmp_path):
    for method, seed in (("uniform", 1), ("adaptive", 2)):
        path = tmp_path / "abrupt" / method / str(seed)
        path.mkdir(parents=True)
        (path / "result.json").write_text(json.dumps(_run(method, seed)))
    with pytest.warns(UserWarning) as caught:
        assert report(tmp_path) == []
    assert any("No comparable" in str(w.message) for w in caught)
    assert len((tmp_path / "summary.csv").read_text().splitlines()) == 1


def test_evaluation_averages_within_each_policy_before_averaging_training_seeds():
    def run(seed, queue, evaluations):
        return {"steps": 50, "workload": "stationary", "method": "uniform", "seed": seed,
                "train": {"avg_queue_veh": queue},
                "evaluation": [{"avg_queue_veh": q} for q in evaluations]}

    train, held = summarize([run(1, 6, [9, 1, 5]), run(2, 10, [1])])
    assert train["avg_queue_veh"] == 8
    assert held["avg_queue_veh"] == 3
    assert held["queue_sd"] == pytest.approx(2 * 2**0.5)
    assert held["n_seeds"] == 2 and held["post_avg_queue"] is None


def test_report_excludes_unfinished_runs_and_handles_warmup(tmp_path):
    path = tmp_path / "abrupt" / "uniform" / "1"
    path.mkdir(parents=True)
    (path.parent / "2").mkdir()
    stats = {"avg_queue_veh": 7, "post_avg_queue": 12}
    (path / "result.json").write_text(json.dumps(
        {"steps": 100, "workload": "abrupt", "method": "uniform", "seed": 1,
         "train": stats, "evaluation": [stats]}))
    (path / "adaptation.csv").write_text("shift_step,offset,queue,delay_veh_s\n50,0,12,60\n")
    (path / "progress.csv").write_text(
        "step,avg_queue_veh,loss,shift,decay,mean_age," + ",".join(f"age_{n}" for n in range(10))
        + "\n50,2,,0,0," + "," * 10 + "\n100,12,0.6,0.7,0,0.5" + ",4" * 10 + "\n"
    )
    report(tmp_path)
    with (tmp_path / "summary.csv").open() as stream:
        train, held = list(csv.DictReader(stream))
    assert train["n_seeds"] == held["n_seeds"] == "1"
    assert train["queue_sd"] == ""
    for f in ("learning", "comparison", "adaptation", "replay"):
        assert (tmp_path / f"{f}.png").stat().st_size > 0
