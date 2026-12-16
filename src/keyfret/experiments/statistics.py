"""Paired uncertainty estimates and significance tests for experiment results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class MeanInterval:
    mean: float
    lower: float
    upper: float


def bootstrap_mean_interval(
    values: list[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    samples: int = 10_000,
    seed: int = 42,
) -> MeanInterval:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return MeanInterval(float("nan"), float("nan"), float("nan"))
    if len(array) == 1 or samples <= 0:
        value = float(array.mean())
        return MeanInterval(value, value, value)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(samples, len(array)))
    means = array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return MeanInterval(
        float(array.mean()),
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1.0 - alpha)),
    )


def paired_wilcoxon(full: list[float], ablated: list[float]) -> float:
    left = np.asarray(full, dtype=np.float64)
    right = np.asarray(ablated, dtype=np.float64)
    valid = np.isfinite(left) & np.isfinite(right)
    differences = left[valid] - right[valid]
    if len(differences) == 0 or np.allclose(differences, 0.0):
        return 1.0
    return float(wilcoxon(differences, zero_method="wilcox", alternative="two-sided").pvalue)


def holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * float(p_values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()
