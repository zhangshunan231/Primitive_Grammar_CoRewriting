"""External structural, geometric, and compactness metrics for ablations."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import hypot

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from keyfret.program.canonicalize import (
    GRAMMAR_OPERATOR_TYPES,
    canonicalize_program,
    count_free_parameters,
    count_operators,
)
from keyfret.program.executor import RenderedPath, execute_program
from keyfret.program.types import NodeType, Point2, ProgramNode, ProgramState


_EVALUATED_OPERATOR_TYPES = GRAMMAR_OPERATOR_TYPES


def _unique_points(points: list[Point2], decimals: int = 8) -> np.ndarray:
    unique = sorted({(round(point.x, decimals), round(point.y, decimals)) for point in points})
    if not unique:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(unique, dtype=np.float64)


def primitive_boundary_points(state: ProgramState) -> np.ndarray:
    endpoints: list[Point2] = []
    for path in execute_program(state):
        endpoints.extend((path.points[0], path.points[-1]))
    return _unique_points(endpoints)


def _matched_points(predicted: np.ndarray, reference: np.ndarray, tolerance: float) -> int:
    if len(predicted) == 0 or len(reference) == 0:
        return 0
    distances = np.linalg.norm(predicted[:, None, :] - reference[None, :, :], axis=2)
    adjacency = csr_matrix(distances <= tolerance)
    matching = maximum_bipartite_matching(adjacency, perm_type="column")
    return int(np.count_nonzero(matching >= 0))


def _precision_recall_f1(matches: int, predicted: int, reference: int) -> tuple[float, float, float]:
    if predicted == 0 and reference == 0:
        return 1.0, 1.0, 1.0
    precision = matches / predicted if predicted else 0.0
    recall = matches / reference if reference else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def boundary_metrics(
    predicted: ProgramState,
    reference: ProgramState,
    *,
    tolerance: float = 0.015,
) -> dict[str, float]:
    predicted_points = primitive_boundary_points(predicted)
    reference_points = primitive_boundary_points(reference)
    matches = _matched_points(predicted_points, reference_points, tolerance)
    precision, recall, f1 = _precision_recall_f1(
        matches, len(predicted_points), len(reference_points)
    )
    return {
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "boundary_matches": float(matches),
        "predicted_boundary_count": float(len(predicted_points)),
        "reference_boundary_count": float(len(reference_points)),
    }


def operator_histogram(state: ProgramState) -> Counter[str]:
    return Counter(
        node.node_type.value
        for node in state.nodes.values()
        if node.node_type in _EVALUATED_OPERATOR_TYPES
    )


def _operator_type_metrics(
    predicted: ProgramState,
    reference: ProgramState,
) -> dict[str, float]:
    """Legacy diagnostic that compares only operator types and multiplicities."""

    predicted_counts = operator_histogram(predicted)
    reference_counts = operator_histogram(reference)
    matches = sum(
        min(predicted_counts[name], reference_counts[name])
        for name in predicted_counts.keys() | reference_counts.keys()
    )
    predicted_total = sum(predicted_counts.values())
    reference_total = sum(reference_counts.values())
    precision, recall, f1 = _precision_recall_f1(
        matches, predicted_total, reference_total
    )
    return {
        "operator_type_precision": precision,
        "operator_type_recall": recall,
        "operator_type_f1": f1,
        "operator_type_matches": float(matches),
    }


def _axis_name(value: object) -> str:
    resolved = str(value).lower()
    if resolved in {"vertical", "x"}:
        return "vertical"
    if resolved in {"horizontal", "y"}:
        return "horizontal"
    return resolved


def _vector_close(
    predicted: object,
    reference: object,
    tolerance: float,
    *,
    allow_sign_flip: bool = False,
) -> bool:
    try:
        left = np.asarray(predicted, dtype=np.float64)
        right = np.asarray(reference, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    if left.shape != (2,) or right.shape != (2,):
        return False
    distances = [float(np.linalg.norm(left - right))]
    if allow_sign_flip:
        distances.append(float(np.linalg.norm(left + right)))
    return min(distances) <= tolerance


def _scalar_close(predicted: object, reference: object, tolerance: float) -> bool:
    try:
        return abs(float(predicted) - float(reference)) <= tolerance
    except (TypeError, ValueError):
        return False


def _operator_parameters_compatible(
    predicted: ProgramNode,
    reference: ProgramNode,
    *,
    tolerance: float,
    count_tolerance: int,
) -> bool:
    if predicted.node_type is not reference.node_type:
        return False
    left = predicted.params
    right = reference.params
    if predicted.node_type is NodeType.CONNECT:
        # A path can be stored in either traversal direction without changing
        # its geometry or connectivity.  Consequently start/start, start/end,
        # and end/end labels are not invariant program semantics.  Child
        # topology and geometric endpoint support are validated when Connect
        # is proposed; Operator F1 therefore matches Connect by relation type
        # rather than by arbitrary path orientation.
        return True
    if predicted.node_type is NodeType.TRANSFORM:
        return (
            int(left.get("quarter_turns", 0)) % 4
            == int(right.get("quarter_turns", 0)) % 4
            and bool(left.get("reflected", False))
            == bool(right.get("reflected", False))
            and _vector_close(
                left.get("translation", [0.0, 0.0]),
                right.get("translation", [0.0, 0.0]),
                tolerance,
            )
        )
    if predicted.node_type is NodeType.REFLECT:
        return (
            _axis_name(left.get("axis")) == _axis_name(right.get("axis"))
            and _scalar_close(left.get("value"), right.get("value"), tolerance)
        )
    if predicted.node_type is NodeType.REPEAT:
        return (
            abs(int(left.get("count", 0)) - int(right.get("count", 0)))
            <= count_tolerance
            and _vector_close(
                left.get("displacement"),
                right.get("displacement"),
                tolerance,
                allow_sign_flip=True,
            )
        )
    if predicted.node_type is NodeType.ROTATE_REPEAT:
        predicted_step = int(left.get("step_quarter_turns", 0)) % 4
        reference_step = int(right.get("step_quarter_turns", 0)) % 4
        return (
            int(left.get("count", 0)) == int(right.get("count", 0))
            and (
                predicted_step == reference_step
                or predicted_step == (-reference_step) % 4
            )
            and _vector_close(
                left.get("center"),
                right.get("center"),
                tolerance,
            )
        )
    if predicted.node_type is NodeType.NEST:
        return (
            abs(int(left.get("count", 0)) - int(right.get("count", 0)))
            <= count_tolerance
            and _vector_close(
                left.get("offset"),
                right.get("offset"),
                tolerance,
                allow_sign_flip=True,
            )
        )
    return left == right


def _operator_nodes(state: ProgramState) -> list[ProgramNode]:
    return [
        node
        for node in state.nodes.values()
        if node.node_type in _EVALUATED_OPERATOR_TYPES
    ]


def get_expanded_operator_support(
    state: ProgramState,
    paths: list[RenderedPath],
    operator_node: ProgramNode,
    *,
    geometry_tolerance: float = 0.03,
) -> set[int]:
    """Return expanded occurrence IDs controlled by one operator node."""

    support = {
        int(path.occurrence_id)
        for path in paths
        if path.occurrence_id is not None
        and operator_node.id in path.operator_ancestors
    }
    if operator_node.node_type is not NodeType.REFLECT or not operator_node.children:
        return support

    parents = {
        child_id: parent
        for parent in state.nodes.values()
        for child_id in parent.children
    }
    parent = parents.get(operator_node.id)
    if parent is None:
        return support
    sibling_ids = [
        child_id for child_id in parent.children if child_id != operator_node.id
    ]
    source_paths = execute_program(state, root_id=operator_node.children[0])
    sibling_occurrences = [
        path
        for path in paths
        if any(
            path.source_leaf_id == sibling_id
            or sibling_id in path.node_ancestors
            for sibling_id in sibling_ids
        )
    ]
    if not source_paths or not sibling_occurrences:
        return support
    costs = np.asarray(
        [
            [
                _rendered_path_distance(source_path, sibling_path)
                for sibling_path in sibling_occurrences
            ]
            for source_path in source_paths
        ],
        dtype=np.float64,
    )
    source_indices, sibling_indices = linear_sum_assignment(costs)
    support.update(
        int(sibling_occurrences[sibling_index].occurrence_id)
        for source_index, sibling_index in zip(source_indices, sibling_indices)
        if costs[source_index, sibling_index] <= geometry_tolerance
        and sibling_occurrences[sibling_index].occurrence_id is not None
    )
    return support


def _expanded_subtree_support(
    paths: list[RenderedPath],
    node_id: str,
) -> set[int]:
    return {
        int(path.occurrence_id)
        for path in paths
        if path.occurrence_id is not None
        and (
            path.source_leaf_id == node_id
            or node_id in path.node_ancestors
        )
    }


def operator_scope_f1(
    predicted_support: set[int],
    reference_support: set[int],
    predicted_to_reference: dict[int, int],
) -> float:
    matched_inside = sum(
        1
        for predicted_id in predicted_support
        if predicted_to_reference.get(predicted_id) in reference_support
    )
    denominator = len(predicted_support) + len(reference_support)
    return 1.0 if denominator == 0 else 2.0 * matched_inside / denominator


def _connect_children_compatible(
    predicted_node: ProgramNode,
    reference_node: ProgramNode,
    predicted_paths: list[RenderedPath],
    reference_paths: list[RenderedPath],
    predicted_to_reference: dict[int, int],
    *,
    scope_threshold: float,
    endpoint_tolerance: float,
) -> bool:
    if len(predicted_node.children) != 2 or len(reference_node.children) != 2:
        return False
    predicted_supports = [
        _expanded_subtree_support(predicted_paths, child)
        for child in predicted_node.children
    ]
    reference_supports = [
        _expanded_subtree_support(reference_paths, child)
        for child in reference_node.children
    ]

    def children_match(order: tuple[int, int]) -> bool:
        return all(
            operator_scope_f1(
                predicted_supports[index],
                reference_supports[order[index]],
                predicted_to_reference,
            )
            >= scope_threshold
            for index in range(2)
        )

    direct = children_match((0, 1))
    swapped = children_match((1, 0))
    if not direct and not swapped:
        return False

    def endpoint_pair(
        node: ProgramNode,
        paths: list[RenderedPath],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        child_paths = [
            [
                path
                for path in paths
                if path.occurrence_id in _expanded_subtree_support(paths, child)
            ]
            for child in node.children
        ]
        if not child_paths[0] or not child_paths[1]:
            return None
        left = child_paths[0][-1]
        right = child_paths[1][0]
        left_point = (
            left.points[0]
            if node.params.get("endpoint_a", "end") == "start"
            else left.points[-1]
        )
        right_point = (
            right.points[0]
            if node.params.get("endpoint_b", "start") == "start"
            else right.points[-1]
        )
        return (
            np.asarray((left_point.x, left_point.y), dtype=np.float64),
            np.asarray((right_point.x, right_point.y), dtype=np.float64),
        )

    predicted_endpoints = endpoint_pair(predicted_node, predicted_paths)
    reference_endpoints = endpoint_pair(reference_node, reference_paths)
    if predicted_endpoints is None or reference_endpoints is None:
        return False
    direct_distance = max(
        float(np.linalg.norm(predicted_endpoints[0] - reference_endpoints[0])),
        float(np.linalg.norm(predicted_endpoints[1] - reference_endpoints[1])),
    )
    swapped_distance = max(
        float(np.linalg.norm(predicted_endpoints[0] - reference_endpoints[1])),
        float(np.linalg.norm(predicted_endpoints[1] - reference_endpoints[0])),
    )
    return min(direct_distance, swapped_distance) <= endpoint_tolerance


def operator_metrics(
    predicted: ProgramState,
    reference: ProgramState,
    *,
    operator_type: NodeType | None = None,
    parameter_tolerance: float = 0.015,
    count_tolerance: int = 1,
    scope_f1_threshold: float = 0.8,
    path_tolerance: float = 0.03,
    occurrence_match: tuple[
        list[RenderedPath],
        list[RenderedPath],
        dict[int, int],
    ] | None = None,
) -> dict[str, float]:
    """Parameter-aware operator F1 after canonicalization.

    A match requires compatible operator type and key parameters. Repeat-like
    counts may differ by ``count_tolerance`` to accommodate terminal-instance
    ambiguity, while continuous parameters use ``parameter_tolerance``.
    Prototype assignment is evaluated separately by prototype F1. The
    type-only score is retained under ``operator_type_*`` for diagnostics.
    """

    predicted = canonicalize_program(predicted)
    reference = canonicalize_program(reference)
    if occurrence_match is None:
        predicted_paths, reference_paths, predicted_to_reference = (
            _match_primitive_occurrences(
                predicted,
                reference,
                path_tolerance=path_tolerance,
            )
        )
    else:
        predicted_paths, reference_paths, predicted_to_reference = occurrence_match
    predicted_nodes = _operator_nodes(predicted)
    reference_nodes = _operator_nodes(reference)
    if operator_type is not None:
        predicted_nodes = [n for n in predicted_nodes if n.node_type is operator_type]
        reference_nodes = [n for n in reference_nodes if n.node_type is operator_type]
    matches = 0
    if predicted_nodes and reference_nodes:
        adjacency = csr_matrix(
            np.asarray(
                [
                    [
                        (
                            _operator_parameters_compatible(
                                predicted_node,
                                reference_node,
                                tolerance=parameter_tolerance,
                                count_tolerance=count_tolerance,
                            )
                            and operator_scope_f1(
                                get_expanded_operator_support(
                                    predicted,
                                    predicted_paths,
                                    predicted_node,
                                    geometry_tolerance=path_tolerance,
                                ),
                                get_expanded_operator_support(
                                    reference,
                                    reference_paths,
                                    reference_node,
                                    geometry_tolerance=path_tolerance,
                                ),
                                predicted_to_reference,
                            )
                            >= scope_f1_threshold
                            and (
                                predicted_node.node_type is not NodeType.CONNECT
                                or _connect_children_compatible(
                                    predicted_node,
                                    reference_node,
                                    predicted_paths,
                                    reference_paths,
                                    predicted_to_reference,
                                    scope_threshold=scope_f1_threshold,
                                    endpoint_tolerance=parameter_tolerance,
                                )
                            )
                        )
                        for reference_node in reference_nodes
                    ]
                    for predicted_node in predicted_nodes
                ],
                dtype=np.int8,
            )
        )
        matching = maximum_bipartite_matching(adjacency, perm_type="column")
        matches = int(np.count_nonzero(matching >= 0))
    precision, recall, f1 = _precision_recall_f1(
        matches,
        len(predicted_nodes),
        len(reference_nodes),
    )
    return {
        "operator_precision": precision,
        "operator_recall": recall,
        "operator_f1": f1,
        "operator_matches": float(matches),
        "predicted_operator_count": float(len(predicted_nodes)),
        "reference_operator_count": float(len(reference_nodes)),
        **_operator_type_metrics(predicted, reference),
    }


def _sample_rendered_path(
    path: RenderedPath,
    samples_per_segment: int = 8,
) -> np.ndarray:
    samples: list[tuple[float, float]] = []
    for start, end in zip(path.points, path.points[1:]):
        segment_length = hypot(end.x - start.x, end.y - start.y)
        count = max(2, int(np.ceil(segment_length * samples_per_segment * 64)))
        for alpha in np.linspace(0.0, 1.0, count, endpoint=True):
            samples.append(
                (
                    start.x + alpha * (end.x - start.x),
                    start.y + alpha * (end.y - start.y),
                )
            )
    return np.asarray(samples, dtype=np.float64)


def _rendered_path_distance(left: RenderedPath, right: RenderedPath) -> float:
    left_points = _sample_rendered_path(left)
    right_points = _sample_rendered_path(right)
    if len(left_points) == 0 or len(right_points) == 0:
        return float("inf")
    left_to_right = cKDTree(right_points).query(left_points, k=1)[0]
    right_to_left = cKDTree(left_points).query(right_points, k=1)[0]
    return 0.5 * (float(np.mean(left_to_right)) + float(np.mean(right_to_left)))


def _path_prototype_id(state: ProgramState, path: RenderedPath) -> str:
    if path.source_instance_id is None:
        raise ValueError("prototype evaluation requires source instance identifiers")
    return state.instances[path.source_instance_id].prototype_id


def _match_primitive_occurrences(
    predicted: ProgramState,
    reference: ProgramState,
    *,
    path_tolerance: float,
) -> tuple[list[RenderedPath], list[RenderedPath], dict[int, int]]:
    """Match expanded occurrences once, retaining unmatched predictions."""

    predicted_paths = execute_program(predicted)
    reference_paths = execute_program(reference)
    predicted_to_reference: dict[int, int] = {}
    if predicted_paths and reference_paths:
        costs = np.asarray(
            [
                [
                    _rendered_path_distance(predicted_path, reference_path)
                    for reference_path in reference_paths
                ]
                for predicted_path in predicted_paths
            ],
            dtype=np.float64,
        )
        predicted_indices, reference_indices = linear_sum_assignment(costs)
        predicted_to_reference = {
            int(predicted_index): int(reference_index)
            for predicted_index, reference_index in zip(
                predicted_indices, reference_indices
            )
            if costs[predicted_index, reference_index] <= path_tolerance
        }
    return predicted_paths, reference_paths, predicted_to_reference


def prototype_metrics(
    predicted: ProgramState,
    reference: ProgramState,
    *,
    path_tolerance: float = 0.03,
    occurrence_match: tuple[
        list[RenderedPath],
        list[RenderedPath],
        dict[int, int],
    ] | None = None,
) -> dict[str, float]:
    """Pairwise prototype-assignment F1 after geometric path matching.

    Expanded paths are first paired by minimum symmetric center-path distance.
    Unmatched occurrences receive unique labels on the opposite side, so they
    cannot create artificial prototype agreement.
    """

    if occurrence_match is None:
        occurrence_match = _match_primitive_occurrences(
            predicted,
            reference,
            path_tolerance=path_tolerance,
        )
    predicted_paths, reference_paths, predicted_to_reference = occurrence_match
    matched = sorted(predicted_to_reference.items())

    matched_predicted = {predicted_index for predicted_index, _ in matched}
    matched_reference = {reference_index for _, reference_index in matched}
    assignments: list[tuple[str, str]] = [
        (
            _path_prototype_id(predicted, predicted_paths[predicted_index]),
            _path_prototype_id(reference, reference_paths[reference_index]),
        )
        for predicted_index, reference_index in matched
    ]
    assignments.extend(
        (
            _path_prototype_id(predicted, path),
            f"__unmatched_predicted_{index}",
        )
        for index, path in enumerate(predicted_paths)
        if index not in matched_predicted
    )
    assignments.extend(
        (
            f"__unmatched_reference_{index}",
            _path_prototype_id(reference, path),
        )
        for index, path in enumerate(reference_paths)
        if index not in matched_reference
    )

    predicted_positive = reference_positive = true_positive = 0
    for left, right in combinations(assignments, 2):
        predicted_same = left[0] == right[0]
        reference_same = left[1] == right[1]
        predicted_positive += int(predicted_same)
        reference_positive += int(reference_same)
        true_positive += int(predicted_same and reference_same)
    precision, recall, f1 = _precision_recall_f1(
        true_positive,
        predicted_positive,
        reference_positive,
    )
    return {
        "prototype_precision": precision,
        "prototype_recall": recall,
        "prototype_f1": f1,
        "prototype_pair_matches": float(true_positive),
        "predicted_prototype_pair_count": float(predicted_positive),
        "reference_prototype_pair_count": float(reference_positive),
        "matched_path_count": float(len(matched)),
        "predicted_path_count": float(len(predicted_paths)),
        "reference_path_count": float(len(reference_paths)),
    }


def _sample_centerlines(state: ProgramState, samples_per_segment: int = 8) -> np.ndarray:
    sampled = [
        _sample_rendered_path(path, samples_per_segment)
        for path in execute_program(state)
    ]
    if not sampled:
        return np.empty((0, 2), dtype=np.float64)
    return np.concatenate(sampled, axis=0)


def _sample_polyline_points(
    polylines: list[tuple[Point2, ...]]
    | tuple[tuple[Point2, ...], ...],
    samples_per_segment: int = 8,
) -> np.ndarray:
    sampled: list[np.ndarray] = []
    for points in polylines:
        for start, end in zip(points, points[1:]):
            segment_length = hypot(end.x - start.x, end.y - start.y)
            count = max(
                2,
                int(np.ceil(segment_length * samples_per_segment * 64)),
            )
            alpha = np.linspace(0.0, 1.0, count, endpoint=True)
            sampled.append(
                np.column_stack(
                    (
                        start.x + alpha * (end.x - start.x),
                        start.y + alpha * (end.y - start.y),
                    )
                )
            )
    if not sampled:
        return np.empty((0, 2), dtype=np.float64)
    return np.concatenate(sampled, axis=0)


def _symmetric_point_set_distance(
    predicted_points: np.ndarray,
    reference_points: np.ndarray,
) -> float:
    if len(predicted_points) == 0 and len(reference_points) == 0:
        return 0.0
    if len(predicted_points) == 0 or len(reference_points) == 0:
        return float("inf")
    predicted_to_reference = cKDTree(reference_points).query(
        predicted_points,
        k=1,
    )[0]
    reference_to_predicted = cKDTree(predicted_points).query(
        reference_points,
        k=1,
    )[0]
    return float(
        0.5
        * (
            float(np.mean(predicted_to_reference))
            + float(np.mean(reference_to_predicted))
        )
    )


def symmetric_polyline_center_path_distance(
    polylines: list[tuple[Point2, ...]]
    | tuple[tuple[Point2, ...], ...],
    reference: ProgramState,
) -> float:
    """Measure external polyline geometry without converting it into the IR."""

    return _symmetric_point_set_distance(
        _sample_polyline_points(polylines),
        _sample_centerlines(reference),
    )


def symmetric_center_path_distance(
    predicted: ProgramState,
    reference: ProgramState,
) -> float:
    return _symmetric_point_set_distance(
        _sample_centerlines(predicted),
        _sample_centerlines(reference),
    )


def evaluate_program(
    predicted: ProgramState,
    reference: ProgramState,
    *,
    boundary_tolerance: float = 0.015,
    operator_parameter_tolerance: float | None = None,
    operator_count_tolerance: int = 1,
    operator_scope_f1_threshold: float = 0.8,
    occurrence_tolerance: float | None = None,
) -> dict[str, float]:
    """Score a program. For V10, pass the evaluation block from configs/v10.yaml.

    Without overrides the generic scorer allows a count difference of one and
    uses a path tolerance of at least 0.03.
    """
    parameter_tolerance = (
        boundary_tolerance
        if operator_parameter_tolerance is None
        else operator_parameter_tolerance
    )
    predicted = canonicalize_program(predicted)
    reference = canonicalize_program(reference)
    path_tolerance = (
        max(0.03, 2.0 * boundary_tolerance)
        if occurrence_tolerance is None
        else occurrence_tolerance
    )
    occurrence_match = _match_primitive_occurrences(
        predicted,
        reference,
        path_tolerance=path_tolerance,
    )
    return {
        **boundary_metrics(predicted, reference, tolerance=boundary_tolerance),
        **prototype_metrics(
            predicted,
            reference,
            path_tolerance=path_tolerance,
            occurrence_match=occurrence_match,
        ),
        **operator_metrics(
            predicted,
            reference,
            parameter_tolerance=parameter_tolerance,
            count_tolerance=operator_count_tolerance,
            scope_f1_threshold=operator_scope_f1_threshold,
            path_tolerance=path_tolerance,
            occurrence_match=occurrence_match,
        ),
        "center_path_distance": symmetric_center_path_distance(predicted, reference),
        "free_parameter_count": float(count_free_parameters(predicted)),
        "prototype_count": float(len(predicted.prototypes)),
        "canonical_operator_count": float(count_operators(predicted)),
        "valid_program_rate": 1.0,
    }
