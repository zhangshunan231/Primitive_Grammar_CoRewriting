"""Skeletonization, topology points, and ordered chain tracing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import remove_small_objects, skeletonize

from keyfret.program.types import Point2


Pixel = tuple[int, int]  # row, column


@dataclass(frozen=True)
class SkeletonFeatures:
    mask: np.ndarray
    points: np.ndarray
    endpoints: tuple[Point2, ...]
    junctions: tuple[Point2, ...]
    breakpoint_candidates: tuple[Point2, ...]
    chains: tuple[tuple[Pixel, ...], ...]


def _neighbors(pixel: Pixel, mask: np.ndarray) -> list[Pixel]:
    row, column = pixel
    height, width = mask.shape
    result: list[Pixel] = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = row + dr, column + dc
        if 0 <= nr < height and 0 <= nc < width and mask[nr, nc]:
            result.append((nr, nc))
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        nr, nc = row + dr, column + dc
        if not (0 <= nr < height and 0 <= nc < width and mask[nr, nc]):
            continue
        # Avoid diagonal shortcuts around an orthogonal corner.
        if mask[row, nc] or mask[nr, column]:
            continue
        result.append((nr, nc))
    return result


def trace_skeleton_chains(mask: np.ndarray) -> tuple[tuple[Pixel, ...], ...]:
    pixels = [tuple(value) for value in np.argwhere(mask)]
    adjacency = {pixel: _neighbors(pixel, mask) for pixel in pixels}
    keys = {pixel for pixel, neighbors in adjacency.items() if len(neighbors) != 2}
    visited: set[frozenset[Pixel]] = set()
    chains: list[tuple[Pixel, ...]] = []

    def trace(start: Pixel, neighbor: Pixel) -> tuple[Pixel, ...]:
        chain = [start, neighbor]
        previous, current = start, neighbor
        visited.add(frozenset((start, neighbor)))
        while current not in keys:
            options = [item for item in adjacency[current] if item != previous]
            if not options:
                break
            following = options[0]
            edge = frozenset((current, following))
            if edge in visited:
                break
            visited.add(edge)
            chain.append(following)
            previous, current = current, following
        return tuple(chain)

    for start in sorted(keys):
        for neighbor in adjacency[start]:
            edge = frozenset((start, neighbor))
            if edge not in visited:
                chains.append(trace(start, neighbor))

    # Components without key pixels are cycles. Trace each remaining edge once.
    for start in pixels:
        for neighbor in adjacency[start]:
            edge = frozenset((start, neighbor))
            if edge not in visited:
                chains.append(trace(start, neighbor))
    return tuple(chain for chain in chains if len(chain) >= 2)


def _to_point(pixel: Pixel, shape: tuple[int, int]) -> Point2:
    row, column = pixel
    height, width = shape
    return Point2((column + 0.5) / width, (row + 0.5) / height)


def extract_skeleton_features(
    foreground: np.ndarray,
    *,
    threshold: float = 0.5,
    min_component_size: int = 8,
    sampling_step: float = 0.01,
) -> SkeletonFeatures:
    binary = foreground >= threshold
    binary = remove_small_objects(binary, max(1, min_component_size))
    mask = skeletonize(binary)
    neighbor_kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_kernel[1, 1] = 0
    neighbor_count = ndimage.convolve(mask.astype(np.uint8), neighbor_kernel, mode="constant")
    endpoint_pixels = [tuple(value) for value in np.argwhere(mask & (neighbor_count == 1))]
    junction_pixels = [tuple(value) for value in np.argwhere(mask & (neighbor_count >= 3))]
    chains = trace_skeleton_chains(mask)

    breakpoints: set[Pixel] = set(endpoint_pixels) | set(junction_pixels)
    step_pixels = max(1, round(sampling_step * max(mask.shape)))
    for chain in chains:
        breakpoints.update(chain[::step_pixels])
        breakpoints.add(chain[-1])
        previous_axis: int | None = None
        for left, right in zip(chain, chain[1:]):
            axis = 0 if abs(right[1] - left[1]) >= abs(right[0] - left[0]) else 1
            if previous_axis is not None and axis != previous_axis:
                breakpoints.add(left)
            previous_axis = axis

    point_pixels = np.argwhere(mask)
    height, width = mask.shape
    normalized = np.stack(
        ((point_pixels[:, 1] + 0.5) / width, (point_pixels[:, 0] + 0.5) / height),
        axis=1,
    ).astype(np.float32) if len(point_pixels) else np.empty((0, 2), dtype=np.float32)
    return SkeletonFeatures(
        mask=mask,
        points=normalized,
        endpoints=tuple(_to_point(pixel, mask.shape) for pixel in endpoint_pixels),
        junctions=tuple(_to_point(pixel, mask.shape) for pixel in junction_pixels),
        breakpoint_candidates=tuple(_to_point(pixel, mask.shape) for pixel in sorted(breakpoints)),
        chains=chains,
    )
