"""Configuration and evaluation utilities for Full V10."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from keyfret.cli import _recovery_config
from keyfret.experiments.metrics import evaluate_program
from keyfret.program.serialization import load_program


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _base_recovery(config: dict[str, Any]):
    values = argparse.Namespace(
        beam_width=None,
        max_depth=None,
        patience=None,
        seed=None,
        skip_optimization=False,
    )
    return _recovery_config(config, values)


def _best_reference_metrics(
    state,
    references: list[Path],
    tolerance: float,
    *,
    operator_parameter_tolerance: float | None = None,
    operator_count_tolerance: int = 1,
    operator_scope_f1_threshold: float = 0.8,
    occurrence_tolerance: float | None = None,
) -> dict[str, float]:
    if not references:
        raise ValueError("every experiment sample requires a reference program")
    candidates = [
        (
            index,
            evaluate_program(
                state,
                load_program(path),
                boundary_tolerance=tolerance,
                operator_parameter_tolerance=operator_parameter_tolerance,
                operator_count_tolerance=operator_count_tolerance,
                operator_scope_f1_threshold=operator_scope_f1_threshold,
                occurrence_tolerance=occurrence_tolerance,
            ),
        )
        for index, path in enumerate(references)
    ]
    index, metrics = max(
        candidates,
        key=lambda item: (
            item[1]["boundary_f1"] + item[1]["operator_f1"],
            -item[1]["center_path_distance"],
            -item[0],
        ),
    )
    return {"reference_index": float(index), **metrics}


def _failed_program_metrics() -> dict[str, float]:
    """Score a missing or invalid program without dropping the test sample."""

    return {
        "reference_index": -1.0,
        "boundary_f1": 0.0,
        "prototype_f1": 0.0,
        "operator_f1": 0.0,
        # Geometry and compactness are undefined when no program exists.
        # Reporting ignores these NaNs while retaining the sample in
        # validity and structural recovery scores.
        "center_path_distance": float("nan"),
        "free_parameter_count": float("nan"),
        "valid_program_rate": 0.0,
    }
