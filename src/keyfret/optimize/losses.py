"""M1 differentiable reconstruction losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from keyfret.render.distance_field import observation_centerline_distance, symmetric_centerline_distance
from keyfret.render.soft_stroke import SoftRender, TensorPath


@dataclass(frozen=True)
class ReconstructionTerms:
    total: Tensor
    image: Tensor
    edge: Tensor
    center_distance: Tensor


def soft_edges_from_foreground(foreground: Tensor) -> Tensor:
    """Sobel edge magnitude for a soft foreground map."""

    kernel_x = foreground.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ) / 4.0
    kernel_y = kernel_x.T.contiguous()
    value = foreground[None, None]
    gx = F.conv2d(value, kernel_x[None, None], padding=1)[0, 0]
    gy = F.conv2d(value, kernel_y[None, None], padding=1)[0, 0]
    return torch.sqrt(gx * gx + gy * gy + 1e-12).clamp(0.0, 1.0)


def reconstruction_terms(
    prediction: SoftRender,
    target: SoftRender,
    *,
    predicted_paths: list[TensorPath],
    target_paths: list[TensorPath] | None,
    target_centerline_points: Tensor | None = None,
    image_weight: float = 1.0,
    edge_weight: float = 0.5,
    center_distance_weight: float = 1.0,
    distance_temperature: float = 0.005,
    samples_per_segment: int = 5,
) -> ReconstructionTerms:
    image = torch.mean(torch.abs(prediction.foreground - target.foreground))
    target_edge = target.edge
    if target_edge.numel() == 0:
        target_edge = soft_edges_from_foreground(target.foreground)
    edge = torch.mean(torch.abs(prediction.edge - target_edge))
    if center_distance_weight == 0:
        center_distance = image.new_zeros(())
    elif target_paths is not None:
        center_distance = symmetric_centerline_distance(
            predicted_paths,
            target_paths,
            temperature=distance_temperature,
            samples_per_segment=samples_per_segment,
        )
    elif (
        target_centerline_points is not None
        and target_centerline_points.numel() > 0
        and target.distance.numel() > 0
    ):
        center_distance = observation_centerline_distance(
            predicted_paths,
            target_centerline_points,
            target.distance,
            temperature=distance_temperature,
            samples_per_segment=samples_per_segment,
        )
    else:
        center_distance = image.new_zeros(())
    total = image_weight * image + edge_weight * edge + center_distance_weight * center_distance
    return ReconstructionTerms(total, image, edge, center_distance)
