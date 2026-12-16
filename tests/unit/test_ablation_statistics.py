import pytest

from keyfret.experiments.statistics import (
    bootstrap_mean_interval,
    holm_adjust,
    paired_wilcoxon,
)


def test_bootstrap_and_paired_statistics_are_deterministic():
    interval = bootstrap_mean_interval([1.0, 2.0, 3.0], samples=200, seed=7)
    assert interval.mean == pytest.approx(2.0)
    assert interval.lower <= interval.mean <= interval.upper
    assert paired_wilcoxon([1.0, 2.0], [1.0, 2.0]) == 1.0
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted[0] == pytest.approx(0.03)
    assert all(0.0 <= value <= 1.0 for value in adjusted)
