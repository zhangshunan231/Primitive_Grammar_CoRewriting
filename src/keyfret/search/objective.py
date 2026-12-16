"""Energy evaluation for canonical program states."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn import functional as F

from keyfret.optimize.continuous import ContinuousProgram, OptimizationTarget
from keyfret.optimize.losses import reconstruction_terms
from keyfret.optimize.regularizers import geometric_regularizer
from keyfret.program.canonicalize import (
    canonicalize_program,
    count_free_parameters,
    count_operators,
)
from keyfret.program.types import ProgramState
from keyfret.render.soft_stroke import SoftRender


@dataclass(frozen=True)
class ObjectiveConfig:
    resolution: int = 64
    image_weight: float = 1.0
    edge_weight: float = 0.5
    center_distance_weight: float = 1.0
    complexity_weight: float = 0.05
    geometry_weight: float = 0.1
    prototype_cost: float = 1.0
    operator_cost: float = 0.02
    free_parameter_cost: float = 1.0
    connection_weight: float = 2.0
    residual_weight: float = 4.0
    bounds_weight: float = 0.1
    edge_temperature: float = 0.005
    centerline_temperature: float = 0.002
    samples_per_segment: int = 5


def _resize(value: Tensor, size: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    result = value.detach().to(device=device, dtype=dtype)
    if result.shape != (size, size):
        result = F.interpolate(
            result[None, None], size=(size, size), mode="bilinear", align_corners=False
        )[0, 0]
    return result


class ScoreTracker:
    """Count evaluations for a single control, sharing limits across its search stages."""

    def __init__(self, limits: dict[str, int] | None = None):
        self.limits = limits
        self.counts = {"64": 0, "192": 0}

    def remaining(self, resolution: int) -> int | None:
        if self.limits is None:
            return None
        key = str(resolution)
        return self.limits[key] - self.counts[key]

    def record(self, resolution: int) -> None:
        left = self.remaining(resolution)
        if left is not None and left <= 0:
            raise RuntimeError(f"Objective budget exhausted at {resolution}")
        self.counts[str(resolution)] += 1


class ProgramObjective:
    """Score reconstruction, canonical complexity, and geometric regularity."""

    def __init__(
        self,
        target: OptimizationTarget,
        reference: ProgramState,
        *,
        config: ObjectiveConfig | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        tracker: ScoreTracker | None = None,
    ) -> None:
        self.tracker = tracker
        self.target = target
        self.reference = canonicalize_program(reference)
        self.config = config or ObjectiveConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self._reference_counts = (
            max(1, len(self.reference.prototypes)),
            max(1, count_operators(self.reference)),
            max(1, count_free_parameters(self.reference)),
        )

    def complexity_terms(self, state: ProgramState) -> dict[str, float]:
        prototype_count = len(state.prototypes)
        operator_count = count_operators(state)
        free_parameter_count = count_free_parameters(state)
        normalized_prototypes = prototype_count / self._reference_counts[0]
        normalized_operators = operator_count / self._reference_counts[1]
        normalized_free = free_parameter_count / self._reference_counts[2]
        complexity = (
            self.config.prototype_cost * normalized_prototypes
            + self.config.operator_cost * normalized_operators
            + self.config.free_parameter_cost * normalized_free
        )
        return {
            "prototype_count": float(prototype_count),
            "operator_count": float(operator_count),
            "free_parameter_count": float(free_parameter_count),
            "complexity": float(complexity),
        }

    def __call__(self, state: ProgramState) -> ProgramState:
        if self.tracker is not None:
            self.tracker.record(self.config.resolution)
        result = canonicalize_program(state)
        model = ContinuousProgram(result, device=self.device, dtype=self.dtype, trainable=False)
        size = self.config.resolution
        with torch.no_grad():
            prediction = model.render(
                size,
                size,
                edge_temperature=self.config.edge_temperature,
                centerline_temperature=self.config.centerline_temperature,
            )
            target_render = SoftRender(
                foreground=_resize(
                    self.target.foreground, size, device=self.device, dtype=self.dtype
                ),
                edge=(
                    _resize(self.target.edge, size, device=self.device, dtype=self.dtype)
                    if self.target.edge is not None
                    else torch.empty(0, device=self.device, dtype=self.dtype)
                ),
                centerline=torch.empty(0, device=self.device, dtype=self.dtype),
                distance=(
                    _resize(
                        self.target.centerline_distance,
                        size,
                        device=self.device,
                        dtype=self.dtype,
                    )
                    if self.target.centerline_distance is not None
                    else torch.empty(0, device=self.device, dtype=self.dtype)
                ),
            )
            centerline_points = (
                self.target.centerline_points.detach().to(
                    device=self.device, dtype=self.dtype
                )
                if self.target.centerline_points is not None
                else None
            )
            terms = reconstruction_terms(
                prediction,
                target_render,
                predicted_paths=model.paths(),
                target_paths=None,
                target_centerline_points=centerline_points,
                image_weight=self.config.image_weight,
                edge_weight=self.config.edge_weight,
                center_distance_weight=self.config.center_distance_weight,
                distance_temperature=self.config.centerline_temperature,
                samples_per_segment=self.config.samples_per_segment,
            )
            geometry = geometric_regularizer(
                model,
                connection_weight=self.config.connection_weight,
                residual_weight=self.config.residual_weight,
                bounds_weight=self.config.bounds_weight,
            )
        complexity = self.complexity_terms(result)
        reconstruction = float(terms.total.cpu())
        geometry_value = float(geometry.cpu())
        energy = (
            reconstruction
            + self.config.complexity_weight * complexity["complexity"]
            + self.config.geometry_weight * geometry_value
        )
        if not isfinite(energy):
            raise FloatingPointError("objective evaluation produced a non-finite energy")
        result.energy = energy
        result.loss_terms = {
            "image": float(terms.image.cpu()),
            "edge": float(terms.edge.cpu()),
            "center_distance": float(terms.center_distance.cpu()),
            "reconstruction": reconstruction,
            "geometry": geometry_value,
            **complexity,
            "total": energy,
        }
        return result
