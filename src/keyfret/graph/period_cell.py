"""Geometric basic-period candidates for complete rectified translation bands."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median

from keyfret.graph.primitive_graph import PrimitiveCandidate, PrimitiveGraph


@dataclass(frozen=True)
class BasicPeriod:
    axis: str
    step: float
    candidate_ids: tuple[str, ...]
    foreground_fraction: float


def _anchor(path: PrimitiveCandidate) -> tuple[float, float]:
    return min(point.x for point in path.points), min(point.y for point in path.points)


def _congruent_paths(
    left: PrimitiveCandidate, right: PrimitiveCandidate, pixel: float
) -> bool:
    if len(left.points) != len(right.points) or abs(left.stroke_width - right.stroke_width) > pixel:
        return False
    spacing_a, spacing_b = left.double_line_spacing, right.double_line_spacing
    if (spacing_a is None) != (spacing_b is None):
        return False
    if spacing_a is not None and spacing_b is not None and abs(spacing_a - spacing_b) > pixel:
        return False

    left_x, left_y = _anchor(left)
    right_x, right_y = _anchor(right)
    dx, dy = right_x - left_x, right_y - left_y
    for points in (right.points, right.points[::-1]):
        errors = [
            max(abs(b.x - a.x - dx), abs(b.y - a.y - dy))
            for a, b in zip(left.points, points, strict=True)
        ]
        if max(errors) <= 4 * pixel and sum(errors) <= 2 * pixel * len(errors):
            return True
    return False


def _band_period(
    paths: tuple[PrimitiveCandidate, ...], pixel: float
) -> tuple[str, float, tuple[str, ...]] | None:
    if len(paths) < 3:
        return None
    if not all(_congruent_paths(paths[0], path, pixel) for path in paths[1:]):
        return None
    anchors = [(_anchor(path), path.id) for path in paths]
    spans = [max(pos[i] for pos, _ in anchors) - min(pos[i] for pos, _ in anchors) for i in (0, 1)]
    axis = 0 if spans[0] >= spans[1] else 1
    anchors.sort(key=lambda anchor: anchor[0][axis])
    adjacent_steps = [b[axis] - a[axis] for (a, _), (b, _) in zip(anchors, anchors[1:])]
    step = median(adjacent_steps)
    if (
        step <= 2 * pixel
        or spans[1 - axis] > 2 * pixel
        or any(abs(gap - step) > 2 * pixel for gap in adjacent_steps)
    ):
        return None
    return ("x", "y")[axis], step, tuple(candidate_id for _, candidate_id in anchors)


def select_basic_period(
    graph: PrimitiveGraph, families: Iterable[tuple[str, ...]]
) -> BasicPeriod | None:
    """Prefer the shortest translation among comparable complete-band supports."""
    foreground = graph.foreground_pixels
    if not foreground:
        return None
    pixel = 1.0 / max(graph.image_shape)
    eligible = []
    for family in families:
        paths = tuple(graph.candidates[candidate_id] for candidate_id in family)
        period = _band_period(paths, pixel)
        if period is None:
            continue
        support = frozenset().union(*(path.support_pixels for path in paths)) & foreground
        disjoint = len({atom for path in paths for atom in path.atom_ids}) == sum(
            len(path.atom_ids) for path in paths
        )
        eligible.append((support, period, disjoint))
    # A family with a shared seam can establish a pitch but cannot serve as a
    # partition. Require dominant foreground support before fixing a period.
    dominant = [item for item in eligible if len(item[0]) >= 0.80 * len(foreground)]
    if not dominant:
        return None

    best_support, _, _ = max(dominant, key=lambda group: len(group[0]))
    comparable = [
        (support, period, disjoint)
        for support, period, disjoint in dominant
        if len(support & best_support) >= 0.95 * len(support | best_support)
    ]
    # Prefer the smallest pitch that can also be realized by non-overlapping
    # atom windows. A nearby phase can omit a shared seam from the fixed units.
    comparable.sort(key=lambda group: (group[1][1], -len(group[0]), group[1][2]))
    for evidence, (axis, step, units), _ in comparable:
        realizations = [
            (support, period)
            for support, period, disjoint in eligible
            if disjoint
            and period[0] == axis
            and abs(period[1] - step) <= 2 * pixel
            and len(period[2]) == len(units)
            and len(support & evidence) >= 0.85 * len(support | evidence)
        ]
        if realizations:
            support, (_, estimated_step, candidate_ids) = max(
                realizations, key=lambda group: (len(group[0]), -abs(group[1][1] - step))
            )
            return BasicPeriod(axis, float(estimated_step), candidate_ids, len(support) / len(foreground))
    return None
