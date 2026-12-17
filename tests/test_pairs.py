import pytest

from analyze_pairs import compare


def test_paired_reductions_use_seed_differences_and_ratio_of_means():
    summary = compare([15, 15, 30], [10, 15, 35])
    assert summary["wins"] == 1 and summary["ties"] == 1 and summary["n_seeds"] == 3
    assert summary["paired_sd"] == 5
    assert summary["reduction_pct"] == 0
    assert compare([10, 30], [5, 25])["reduction_pct"] == 25


def test_missing_seed_or_zero_reference():
    with pytest.raises(ValueError):
        compare([5], [6, 7])
    one = compare([0], [5])
    assert one["reduction_pct"] is None and one["paired_sd"] is None
    assert one["mean_reduction"] == -5
