"""Potential geometric relations between primitive candidates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import exp, hypot
from typing import TYPE_CHECKING, Any

import numpy as np

from keyfret.program.types import AxisDirection

if TYPE_CHECKING:
    from keyfret.graph.primitive_graph import PrimitiveCandidate


RELATIVE_GEOMETRY_TOLERANCE = 0.35


class RelationType(Enum):
    ENDPOINT_COMPATIBLE = "endpoint_compatible"
    COLLINEAR = "collinear"
    PARALLEL = "parallel"
    SHAPE_SIMILAR = "shape_similar"
    TRANSLATION_MATCH = "translation_match"
    REFLECTION_MATCH = "reflection_match"
    ROTATION_MATCH = "rotation_match"
    CONTAINMENT = "containment"
    OFFSET_COMPATIBLE = "offset_compatible"


@dataclass(frozen=True)
class RelationEdge:
    source_id: str
    target_id: str
    relation_type: RelationType
    score: float
    metadata: dict[str, Any]


def _endpoint_distance(left: "PrimitiveCandidate", right: "PrimitiveCandidate") -> tuple[float, tuple[int, int]]:
    pairs = (
        (left.points[0], right.points[0]),
        (left.points[0], right.points[-1]),
        (left.points[-1], right.points[0]),
        (left.points[-1], right.points[-1]),
    )
    distances = [hypot(a.x - b.x, a.y - b.y) for a, b in pairs]
    index = int(np.argmin(distances))
    return distances[index], ((0, 0), (0, -1), (-1, 0), (-1, -1))[index]


def _length_score(left: "PrimitiveCandidate", right: "PrimitiveCandidate") -> float:
    if len(left.lengths) != len(right.lengths):
        return 0.0
    a = np.asarray(left.lengths, dtype=np.float64)
    b = np.asarray(right.lengths, dtype=np.float64)
    scale = max(float(np.mean(a)), float(np.mean(b)), 1e-8)
    return float(
        exp(
            -float(np.mean(np.abs(a - b)))
            / (RELATIVE_GEOMETRY_TOLERANCE * scale)
        )
    )


def _width_score(left: "PrimitiveCandidate", right: "PrimitiveCandidate") -> float:
    scale = max(left.stroke_width, right.stroke_width, 1e-8)
    return exp(
        -abs(left.stroke_width - right.stroke_width)
        / (RELATIVE_GEOMETRY_TOLERANCE * scale)
    )


def _rotate_direction(direction: AxisDirection, turns: int) -> AxisDirection:
    x, y = direction.vector
    for _ in range(turns % 4):
        x, y = -y, x
    vectors = {
        (1, 0): AxisDirection.RIGHT,
        (0, -1): AxisDirection.UP,
        (-1, 0): AxisDirection.LEFT,
        (0, 1): AxisDirection.DOWN,
    }
    return vectors[(round(x), round(y))]


def _reflect_direction(direction: AxisDirection, vertical: bool) -> AxisDirection:
    x, y = direction.vector
    x, y = ((-x, y) if vertical else (x, -y))
    return {
        (1.0, 0.0): AxisDirection.RIGHT,
        (0.0, -1.0): AxisDirection.UP,
        (-1.0, 0.0): AxisDirection.LEFT,
        (0.0, 1.0): AxisDirection.DOWN,
    }[(x, y)]


def infer_relations(
    left: "PrimitiveCandidate",
    right: "PrimitiveCandidate",
    *,
    endpoint_tolerance: float,
    score_threshold: float,
) -> list[RelationEdge]:
    edges: list[RelationEdge] = []
    support_score = (left.confidence + right.confidence) / 2.0
    width_score = _width_score(left, right)
    distance, endpoint_pair = _endpoint_distance(left, right)
    endpoint_score = exp(-distance / max(endpoint_tolerance, 1e-8))
    if distance <= endpoint_tolerance * 2.0:
        score = 0.55 * endpoint_score + 0.25 * support_score + 0.2 * width_score
        if score >= score_threshold:
            edges.append(
                RelationEdge(
                    left.id,
                    right.id,
                    RelationType.ENDPOINT_COMPATIBLE,
                    score,
                    {"distance": distance, "endpoint_pair": endpoint_pair},
                )
            )

    same_shape = left.directions == right.directions
    length_score = _length_score(left, right)
    shape_score = (1.0 if same_shape else 0.0) * 0.55 + 0.25 * length_score + 0.2 * width_score
    if same_shape and shape_score >= score_threshold:
        edges.append(RelationEdge(left.id, right.id, RelationType.SHAPE_SIMILAR, shape_score, {}))
        displacement = (
            right.points[0].x - left.points[0].x,
            right.points[0].y - left.points[0].y,
        )
        translation_score = 0.6 * length_score + 0.2 * width_score + 0.2 * support_score
        if translation_score >= score_threshold:
            edges.append(
                RelationEdge(
                    left.id,
                    right.id,
                    RelationType.TRANSLATION_MATCH,
                    translation_score,
                    {"displacement": displacement},
                )
            )

    if len(left.directions) == len(right.directions):
        for turns in (1, 2, 3):
            transformed = tuple(_rotate_direction(direction, turns) for direction in left.directions)
            if transformed == right.directions:
                score = 0.6 * length_score + 0.2 * width_score + 0.2 * support_score
                if score >= score_threshold:
                    edges.append(
                        RelationEdge(
                            left.id,
                            right.id,
                            RelationType.ROTATION_MATCH,
                            score,
                            {"quarter_turns": turns},
                        )
                    )
                break
        for vertical in (True, False):
            transformed = tuple(_reflect_direction(direction, vertical) for direction in left.directions)
            if transformed == right.directions:
                score = 0.6 * length_score + 0.2 * width_score + 0.2 * support_score
                if score >= score_threshold:
                    edges.append(
                        RelationEdge(
                            left.id,
                            right.id,
                            RelationType.REFLECTION_MATCH,
                            score,
                            {"axis": "vertical" if vertical else "horizontal"},
                        )
                    )
                break

    left_atoms, right_atoms = set(left.atom_ids), set(right.atom_ids)
    if left_atoms != right_atoms and (left_atoms < right_atoms or right_atoms < left_atoms):
        edges.append(
            RelationEdge(
                left.id,
                right.id,
                RelationType.CONTAINMENT,
                1.0,
                {"container": right.id if left_atoms < right_atoms else left.id},
            )
        )

    if len(left.directions) == len(right.directions) == 1:
        left_axis = left.directions[0] in (AxisDirection.LEFT, AxisDirection.RIGHT)
        right_axis = right.directions[0] in (AxisDirection.LEFT, AxisDirection.RIGHT)
        if left_axis == right_axis:
            collinear_distance = (
                abs(left.points[0].y - right.points[0].y)
                if left_axis
                else abs(left.points[0].x - right.points[0].x)
            )
            relation = (
                RelationType.COLLINEAR
                if collinear_distance <= endpoint_tolerance
                else RelationType.PARALLEL
            )
            score = 0.45 * length_score + 0.25 * width_score + 0.3 * support_score
            if score >= score_threshold:
                edges.append(
                    RelationEdge(
                        left.id,
                        right.id,
                        relation,
                        score,
                        {"offset": collinear_distance},
                    )
                )
    return edges
