"""Differentiable center-path distance functions."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from keyfret.render.soft_stroke import TensorPath, collect_segments, path_centerlines


def soft_point_to_segments_distance(
    points: Tensor,
    segments: list[tuple[Tensor, Tensor, Tensor]],
    *,
    temperature: float = 0.005,
) -> Tensor:
    """Positive soft-min distance from ``[N,2]`` points to finite segments."""

    if not segments:
        raise ValueError("at least one segment is required")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    starts = torch.stack([segment[0] for segment in segments])
    ends = torch.stack([segment[1] for segment in segments])
    vectors = ends - starts
    length_squared = torch.sum(vectors * vectors, dim=-1).clamp_min(1e-12)
    relative = points[:, None, :] - starts[None, :, :]
    projection = torch.sum(relative * vectors[None, :, :], dim=-1) / length_squared[None, :]
    projection = projection.clamp(0.0, 1.0)
    closest = starts[None, :, :] + projection[..., None] * vectors[None, :, :]
    distances = torch.linalg.vector_norm(points[:, None, :] - closest, dim=-1)
    weights = torch.softmax(-distances / temperature, dim=1)
    return torch.sum(weights * distances, dim=1)


def sample_path_points(paths: list[TensorPath], samples_per_segment: int = 5) -> Tensor:
    """Uniformly sample all centerline segments, retaining differentiability."""

    if samples_per_segment < 2:
        raise ValueError("samples_per_segment must be >= 2")
    samples: list[Tensor] = []
    for path in paths:
        for centerline in path_centerlines(path):
            fractions = torch.linspace(
                0.0,
                1.0,
                samples_per_segment,
                device=centerline.device,
                dtype=centerline.dtype,
            )
            for start, end in zip(centerline, centerline[1:]):
                samples.append(start[None, :] + fractions[:, None] * (end - start)[None, :])
    if not samples:
        raise ValueError("paths must contain at least one segment")
    return torch.cat(samples, dim=0)


def symmetric_centerline_distance(
    predicted: list[TensorPath],
    target: list[TensorPath],
    *,
    temperature: float = 0.005,
    samples_per_segment: int = 5,
) -> Tensor:
    """Symmetric sampled finite-segment distance between two path collections."""

    predicted_points = sample_path_points(predicted, samples_per_segment)
    target_points = sample_path_points(target, samples_per_segment)
    predicted_segments = collect_segments(predicted)
    target_segments = collect_segments(target)
    forward = soft_point_to_segments_distance(
        target_points, predicted_segments, temperature=temperature
    ).mean()
    backward = soft_point_to_segments_distance(
        predicted_points, target_segments, temperature=temperature
    ).mean()
    return forward + backward


def observation_centerline_distance(
    predicted: list[TensorPath],
    observation_points: Tensor,
    observation_distance_field: Tensor,
    *,
    temperature: float = 0.005,
    samples_per_segment: int = 5,
) -> Tensor:
    """Bidirectional loss against fixed preprocessed observation features."""

    predicted_segments = collect_segments(predicted)
    forward = soft_point_to_segments_distance(
        observation_points, predicted_segments, temperature=temperature
    ).mean()
    predicted_points = sample_path_points(predicted, samples_per_segment)
    # grid_sample expects normalized x/y coordinates in [-1, 1].
    grid = (predicted_points * 2.0 - 1.0).reshape(1, 1, -1, 2)
    sampled = F.grid_sample(
        observation_distance_field[None, None],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).reshape(-1)
    return forward + sampled.mean()
