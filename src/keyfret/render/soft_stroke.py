"""Differentiable rendering of finite-width orthogonal polylines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor


@dataclass(frozen=True)
class TensorPath:
    """A differentiable center path in normalized image coordinates."""

    points: Tensor  # [vertices, 2]
    stroke_width: Tensor  # scalar
    double_line_spacing: Tensor | None = None
    source_instance_id: str | None = None


@dataclass(frozen=True)
class SoftRender:
    foreground: Tensor  # [H, W], 0..1 foreground coverage
    edge: Tensor  # [H, W], 0..1 soft stroke-boundary response
    centerline: Tensor  # [H, W], 0..1 centerline response
    distance: Tensor  # [H, W], distance to the nearest rendered centerline


def pixel_grid(
    height: int,
    width: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> Tensor:
    """Return normalized pixel-center coordinates with shape ``[H, W, 2]``."""

    ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def point_segment_distance(points: Tensor, start: Tensor, end: Tensor, eps: float = 1e-12) -> Tensor:
    """Distance from arbitrary ``[..., 2]`` points to one finite segment."""

    segment = end - start
    length_squared = torch.sum(segment * segment).clamp_min(eps)
    projection = torch.sum((points - start) * segment, dim=-1) / length_squared
    projection = projection.clamp(0.0, 1.0)
    closest = start + projection.unsqueeze(-1) * segment
    return torch.linalg.vector_norm(points - closest, dim=-1)


def offset_tensor_polyline(points: Tensor, offset: Tensor) -> Tensor:
    """Differentiably offset an orthogonal polyline with miter joins."""

    segments = points[1:] - points[:-1]
    lengths = torch.linalg.vector_norm(segments, dim=-1, keepdim=True).clamp_min(1e-12)
    tangents = segments / lengths
    normals = torch.stack((-tangents[:, 1], tangents[:, 0]), dim=-1)
    if points.shape[0] == 2:
        vertex_normals = torch.stack((normals[0], normals[0]))
    else:
        vertex_normals = torch.cat(
            (normals[:1], normals[:-1] + normals[1:], normals[-1:]), dim=0
        )
    return points + offset * vertex_normals


def path_centerlines(path: TensorPath) -> tuple[Tensor, ...]:
    if path.double_line_spacing is None:
        return (path.points,)
    half = path.double_line_spacing / 2.0
    return offset_tensor_polyline(path.points, half), offset_tensor_polyline(path.points, -half)


def collect_segments(paths: Iterable[TensorPath]) -> list[tuple[Tensor, Tensor, Tensor]]:
    """Collect ``(start, end, stroke_width)`` triples from rendered centerlines."""

    segments: list[tuple[Tensor, Tensor, Tensor]] = []
    for path in paths:
        for centerline in path_centerlines(path):
            segments.extend(
                (centerline[index], centerline[index + 1], path.stroke_width)
                for index in range(centerline.shape[0] - 1)
            )
    return segments


def render_soft_paths(
    paths: list[TensorPath],
    *,
    height: int,
    width: int,
    edge_temperature: float = 0.005,
    centerline_width: float | None = None,
    centerline_temperature: float = 0.002,
) -> SoftRender:
    """Render soft foreground, edge, centerline, and centerline distance maps.

    Segment coverage follows ``sigmoid((stroke_width / 2 - distance) / tau)``
    and multiple segments are combined as a probabilistic union.
    """

    if not paths:
        raise ValueError("at least one path is required for soft rendering")
    if height <= 0 or width <= 0:
        raise ValueError("render dimensions must be positive")
    if edge_temperature <= 0 or centerline_temperature <= 0:
        raise ValueError("render temperatures must be positive")

    reference = paths[0].points
    grid = pixel_grid(height, width, device=reference.device, dtype=reference.dtype)
    segments = collect_segments(paths)
    if not segments:
        raise ValueError("paths must contain at least one segment")

    foreground_remaining = torch.ones((height, width), device=reference.device, dtype=reference.dtype)
    edge_remaining = torch.ones_like(foreground_remaining)
    center_remaining = torch.ones_like(foreground_remaining)
    nearest = torch.full_like(foreground_remaining, torch.inf)
    resolved_center_width = centerline_width or (1.0 / max(height, width))

    for start, end, stroke_width in segments:
        distance = point_segment_distance(grid, start, end)
        nearest = torch.minimum(nearest, distance)
        coverage = torch.sigmoid((stroke_width / 2.0 - distance) / edge_temperature)
        # A Gaussian boundary response is smooth on either side of the stroke edge.
        edge_response = torch.exp(
            -0.5 * ((distance - stroke_width / 2.0) / edge_temperature) ** 2
        )
        center_response = torch.sigmoid(
            (resolved_center_width / 2.0 - distance) / centerline_temperature
        )
        foreground_remaining = foreground_remaining * (1.0 - coverage)
        edge_remaining = edge_remaining * (1.0 - edge_response)
        center_remaining = center_remaining * (1.0 - center_response)

    return SoftRender(
        foreground=(1.0 - foreground_remaining).clamp(0.0, 1.0),
        edge=(1.0 - edge_remaining).clamp(0.0, 1.0),
        centerline=(1.0 - center_remaining).clamp(0.0, 1.0),
        distance=nearest,
    )
