"""M4 correspondence detection and grammar-operator proposal voting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import ceil, exp, hypot

import numpy as np

from keyfret.program.executor import execute_program
from keyfret.program.types import NodeType, ProgramState
from keyfret.rewrite.base import RewriteProposal
from keyfret.rewrite.proposals import (
    generate_m3_proposals,
    prototypes_geometrically_compatible,
)
from keyfret.rewrite.utils import parent_map


def _row_norms(values: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(values * values, axis=-1))


@dataclass(frozen=True)
class TranslationCorrespondence:
    left_node_id: str
    right_node_id: str
    displacement: tuple[float, float]
    score: float


@dataclass(frozen=True)
class ReflectionVote:
    left_node_id: str
    right_node_id: str
    axis: str
    value: float
    error: float


@dataclass(frozen=True)
class RotationVote:
    left_node_id: str
    right_node_id: str
    quarter_turns: int
    center: tuple[float, float]
    error: float
    reversed_correspondence: bool


@dataclass(frozen=True)
class _LeafInfo:
    node_id: str
    instance_id: str
    prototype_id: str
    parent_id: str
    position: tuple[float, float]
    quarter_turns: int
    reflected: bool
    boundary_truncated: bool


def _prototypes_geometrically_compatible(
    state: ProgramState,
    left: _LeafInfo,
    right: _LeafInfo,
) -> bool:
    """Whether two leaves can share one procedural operator without tying."""

    return prototypes_geometrically_compatible(
        [state.prototypes[left.prototype_id], state.prototypes[right.prototype_id]]
    )


def _merge_geometrically_compatible_buckets(
    state: ProgramState,
    infos: list[_LeafInfo],
) -> list[list[_LeafInfo]]:
    """Group leaves by prototype, then merge buckets that are interchangeable."""
    by_prototype: dict[str, list[_LeafInfo]] = defaultdict(list)
    for info in infos:
        by_prototype[info.prototype_id].append(info)
    merged: list[list[_LeafInfo]] = []
    for bucket in by_prototype.values():
        for existing in merged:
            if _prototypes_geometrically_compatible(state, existing[0], bucket[0]):
                existing.extend(bucket)
                break
        else:
            merged.append(list(bucket))
    return merged


def _leaf_infos(state: ProgramState) -> list[_LeafInfo]:
    parents = parent_map(state)
    result = []
    for node_id, node in state.nodes.items():
        if node.node_type is not NodeType.INSTANCE or node_id not in parents:
            continue
        instance = state.instances[node.params["instance_id"]]
        transform = instance.transform
        result.append(
            _LeafInfo(
                node_id,
                instance.id,
                instance.prototype_id,
                parents[node_id],
                (transform.tx + transform.residual_dx, transform.ty + transform.residual_dy),
                transform.quarter_turns % 4,
                transform.reflected,
                instance.boundary_truncated or instance.visible_segment_range is not None,
            )
        )
    result = [info for info in result if not info.boundary_truncated]
    return result


def detect_translation_correspondences(state: ProgramState) -> list[TranslationCorrespondence]:
    correspondences = []
    for left, right in combinations(_leaf_infos(state), 2):
        if (
            left.parent_id != right.parent_id
            or left.prototype_id != right.prototype_id
            or left.quarter_turns != right.quarter_turns
            or left.reflected != right.reflected
        ):
            continue
        displacement = (
            right.position[0] - left.position[0],
            right.position[1] - left.position[1],
        )
        if hypot(*displacement) <= 1e-9:
            continue
        correspondences.append(
            TranslationCorrespondence(left.node_id, right.node_id, displacement, 1.0)
        )
    return correspondences


def detect_repeat_runs(
    state: ProgramState, *, position_tolerance: float = 0.015
) -> list[RewriteProposal]:
    groups: dict[tuple, list[_LeafInfo]] = defaultdict(list)
    for info in _leaf_infos(state):
        groups[(info.parent_id, info.quarter_turns, info.reflected)].append(info)
    proposals = []
    for group_index, infos in enumerate(groups.values()):
        buckets = _merge_geometrically_compatible_buckets(state, infos)
        for merged_index, infos in enumerate(buckets):
            if len(infos) < 2:
                continue
            # A compatible prototype can also be used by an unrelated
            # singleton.  Fit the complete group first, then robust
            # leave-one-out subsets so one such instance cannot suppress an
            # otherwise clear Repeat.
            subsets = [tuple(infos)]
            if len(infos) >= 4:
                all_positions = np.asarray(
                    [info.position for info in infos],
                    dtype=np.float64,
                )
                axis = int(np.argmax(np.ptp(all_positions, axis=0)))
                ordered_indices = sorted(
                    range(len(infos)),
                    key=lambda item: (
                        infos[item].position[axis],
                        infos[item].position[1 - axis],
                        infos[item].node_id,
                    ),
                )
                subsets.extend(
                    tuple(
                        info
                        for index, info in enumerate(infos)
                        if index != omitted
                    )
                    for omitted in (ordered_indices[0], ordered_indices[-1])
                )
            seen_targets: set[tuple[str, ...]] = set()
            for subset_index, subset in enumerate(subsets):
                positions = np.asarray(
                    [info.position for info in subset],
                    dtype=np.float64,
                )
                spread = np.ptp(positions, axis=0)
                axis = int(np.argmax(spread))
                ordered = sorted(
                    subset,
                    key=lambda info: (
                        info.position[axis],
                        info.position[1 - axis],
                        info.node_id,
                    ),
                )
                targets = tuple(info.node_id for info in ordered)
                if targets in seen_targets:
                    continue
                seen_targets.add(targets)
                if (
                    len(ordered) == 2
                    and len(
                        state.prototypes[ordered[0].prototype_id].directions
                    )
                    < 2
                ):
                    # Two parallel rails support prototype sharing, but do
                    # not by themselves distinguish Repeat from independent
                    # placement.
                    continue
                ordered_positions = np.asarray(
                    [info.position for info in ordered]
                )
                indices = np.arange(len(ordered), dtype=np.float64)
                centered_indices = indices - float(np.mean(indices))
                denominator = float(centered_indices @ centered_indices)
                displacement = (
                    centered_indices[:, None]
                    * (
                        ordered_positions
                        - np.mean(ordered_positions, axis=0)
                    )
                ).sum(axis=0) / max(denominator, 1e-12)
                if (
                    hypot(float(displacement[0]), float(displacement[1]))
                    <= 1e-9
                ):
                    continue
                # The supported vocabulary is rectilinear.  Skeleton
                # endpoints can jitter by one or two pixels, and an
                # unconstrained line fit turns that noise into cumulative
                # row drift across a Repeat.  Snap a clearly dominant run to
                # its horizontal/vertical axis, then refit the origin with
                # the constrained displacement.
                dominant_axis = int(np.argmax(np.abs(displacement)))
                minor_axis = 1 - dominant_axis
                axis_snapped = bool(
                    abs(float(displacement[minor_axis]))
                    <= 2.0 * position_tolerance
                )
                if axis_snapped:
                    displacement[minor_axis] = 0.0
                origin = (
                    np.mean(ordered_positions, axis=0)
                    - float(np.mean(indices)) * displacement
                )
                expected = (
                    origin[None, :]
                    + np.arange(len(ordered))[:, None]
                    * displacement[None, :]
                )
                residuals = ordered_positions - expected
                cross_axis_tolerance = position_tolerance
                if axis_snapped:
                    dominant_error = float(
                        np.max(np.abs(residuals[:, dominant_axis]))
                    )
                    cross_axis_error = float(
                        np.max(np.abs(residuals[:, minor_axis]))
                    )
                    cross_axis_tolerance = 2.0 * position_tolerance
                    if (
                        dominant_error > position_tolerance
                        or cross_axis_error > cross_axis_tolerance
                    ):
                        continue
                    error = max(dominant_error, cross_axis_error)
                else:
                    error = float(np.max(_row_norms(residuals)))
                    if error > position_tolerance:
                        continue
                proposals.append(
                    RewriteProposal(
                        (
                            f"repeat_run:{group_index:04d}:{merged_index:04d}"
                            f":{subset_index:04d}"
                        ),
                        "repeat",
                        targets,
                        cheap_score=exp(
                            -error / max(position_tolerance, 1e-8)
                        ),
                        metadata={
                            "count": len(ordered),
                            "origin": origin.tolist(),
                            "displacement": displacement.tolist(),
                            "position_tolerance": position_tolerance,
                            "cross_axis_tolerance": cross_axis_tolerance,
                            "fit_error": error,
                            "robust_subset": len(subset) != len(infos),
                            "axis_snapped": axis_snapped,
                        },
                    )
                )
    return proposals


def _cluster_axis(
    infos: list[_LeafInfo],
    axis: int,
    tolerance: float,
) -> list[tuple[float, list[_LeafInfo]]]:
    clusters: list[list[_LeafInfo]] = []
    for info in sorted(
        infos,
        key=lambda item: (item.position[axis], item.node_id),
    ):
        if not clusters:
            clusters.append([info])
            continue
        center = float(
            np.mean([item.position[axis] for item in clusters[-1]])
        )
        if abs(info.position[axis] - center) <= tolerance:
            clusters[-1].append(info)
        else:
            clusters.append([info])
    return [
        (
            float(np.mean([item.position[axis] for item in cluster])),
            cluster,
        )
        for cluster in clusters
    ]


def detect_grid_repeat_proposals(
    state: ProgramState,
    *,
    position_tolerance: float = 0.015,
) -> list[RewriteProposal]:
    """Detect complete axis-aligned lattices and emit nested Repeat rewrites."""

    groups: dict[tuple, list[_LeafInfo]] = defaultdict(list)
    for info in _leaf_infos(state):
        groups[
            (
                info.parent_id,
                info.prototype_id,
                info.quarter_turns,
                info.reflected,
            )
        ].append(info)
    proposals = []
    for group_index, infos in enumerate(groups.values()):
        if len(infos) < 4:
            continue
        # Skeleton endpoints at opposite image boundaries can differ by about
        # one pixel even when they belong to the same lattice row or column.
        # Use a wider grouping window, then enforce the original tolerance on
        # the fitted cell residual below.
        cluster_tolerance = 2.0 * position_tolerance
        x_clusters = _cluster_axis(infos, 0, cluster_tolerance)
        y_clusters = _cluster_axis(infos, 1, cluster_tolerance)
        columns, rows = len(x_clusters), len(y_clusters)
        if columns < 2 or rows < 2 or columns * rows != len(infos):
            continue
        x_values = np.asarray([item[0] for item in x_clusters])
        y_values = np.asarray([item[0] for item in y_clusters])
        x_steps = np.diff(x_values)
        y_steps = np.diff(y_values)
        column_step = float(np.mean(x_steps))
        row_step = float(np.mean(y_steps))
        if (
            column_step <= position_tolerance
            or row_step <= position_tolerance
            or float(np.max(np.abs(x_steps - column_step))) > position_tolerance
            or float(np.max(np.abs(y_steps - row_step))) > position_tolerance
        ):
            continue
        cells: dict[tuple[int, int], _LeafInfo] = {}
        fit_error = 0.0
        for info in infos:
            column = int(np.argmin(np.abs(x_values - info.position[0])))
            row = int(np.argmin(np.abs(y_values - info.position[1])))
            key = (row, column)
            if key in cells:
                cells = {}
                break
            error = hypot(
                info.position[0] - float(x_values[column]),
                info.position[1] - float(y_values[row]),
            )
            if error > position_tolerance:
                cells = {}
                break
            cells[key] = info
            fit_error = max(fit_error, error)
        if len(cells) != rows * columns:
            continue
        targets = tuple(
            cells[(row, column)].node_id
            for row in range(rows)
            for column in range(columns)
        )
        proposals.append(
            RewriteProposal(
                f"grid_repeat:{group_index:04d}:{rows}x{columns}",
                "grid_repeat",
                targets,
                cheap_score=exp(
                    -fit_error / max(position_tolerance, 1e-8)
                ),
                metadata={
                    "row_count": rows,
                    "column_count": columns,
                    "origin": [float(x_values[0]), float(y_values[0])],
                    "column_displacement": [column_step, 0.0],
                    "row_displacement": [0.0, row_step],
                    "position_tolerance": position_tolerance,
                    "fit_error": fit_error,
                    "expected_parameter_reduction": float(
                        max(0, 4 * (len(targets) - 1) - 4)
                    ),
                },
            )
        )
    return proposals


def _path_points(state: ProgramState, node_id: str) -> np.ndarray:
    path = execute_program(state, root_id=node_id)[0]
    return np.asarray([(point.x, point.y) for point in path.points], dtype=np.float64)


def detect_reflection_votes(
    state: ProgramState, *, geometry_tolerance: float = 0.015
) -> list[ReflectionVote]:
    votes: list[ReflectionVote] = []
    infos = _leaf_infos(state)
    for left, right in combinations(infos, 2):
        if left.parent_id != right.parent_id or not _prototypes_geometrically_compatible(
            state, left, right
        ):
            continue
        if len(state.prototypes[left.prototype_id].directions) < 2:
            # A single segment is invariant under several reflection/rotation
            # explanations; geometry alone cannot justify an explicit
            # symmetry operator for a pair of rails.
            continue
        left_points = _path_points(state, left.node_id)
        right_points = _path_points(state, right.node_id)
        if left_points.shape != right_points.shape:
            continue
        for axis_index, axis_name in ((0, "vertical"), (1, "horizontal")):
            best: tuple[float, float] | None = None
            for target in (right_points, right_points[::-1]):
                value = float(np.median((left_points[:, axis_index] + target[:, axis_index]) / 2.0))
                reflected = left_points.copy()
                reflected[:, axis_index] = 2.0 * value - reflected[:, axis_index]
                error = float(np.max(_row_norms(reflected - target)))
                if best is None or error < best[1]:
                    best = (value, error)
            assert best is not None
            if best[1] <= geometry_tolerance:
                votes.append(
                    ReflectionVote(left.node_id, right.node_id, axis_name, best[0], best[1])
                )
    return votes


def _translation_alignment(
    reference: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, float]:
    if reference.shape != target.shape:
        return np.zeros(2, dtype=np.float64), float("inf")
    best_translation = np.zeros(2, dtype=np.float64)
    best_error = float("inf")
    for candidate in (target, target[::-1]):
        translation = np.median(candidate - reference, axis=0)
        error = float(
            np.max(
                _row_norms(
                    reference + translation[None, :] - candidate
                )
            )
        )
        if error < best_error:
            best_translation = translation
            best_error = error
    return best_translation, best_error


def detect_reflection_pair_repeat_runs(
    state: ProgramState,
    votes: list[ReflectionVote] | None = None,
    *,
    position_tolerance: float = 0.015,
    geometry_tolerance: float = 0.015,
) -> list[RewriteProposal]:
    """Build horizontal Repeat seeds directly from aligned reflection pairs."""

    resolved_votes = (
        votes
        if votes is not None
        else detect_reflection_votes(
            state,
            geometry_tolerance=geometry_tolerance,
        )
    )
    infos = _leaf_infos(state)
    info_by_node = {info.node_id: info for info in infos}
    path_cache = {
        info.node_id: _path_points(state, info.node_id)
        for info in infos
    }
    by_parent: dict[str, list[tuple[float, str, str, float]]] = (
        defaultdict(list)
    )
    for vote in resolved_votes:
        if vote.axis != "horizontal":
            continue
        left = info_by_node.get(vote.left_node_id)
        right = info_by_node.get(vote.right_node_id)
        if (
            left is None
            or right is None
            or left.parent_id != right.parent_id
        ):
            continue
        left_y = float(np.mean(path_cache[left.node_id][:, 1]))
        right_y = float(np.mean(path_cache[right.node_id][:, 1]))
        if abs(left_y - right_y) <= 2.0 * geometry_tolerance:
            continue
        top_id, bottom_id = (
            (left.node_id, right.node_id)
            if left_y < right_y
            else (right.node_id, left.node_id)
        )
        top_y = min(left_y, right_y)
        bottom_y = max(left_y, right_y)
        if not (
            top_y + geometry_tolerance < vote.value
            and vote.value < bottom_y - geometry_tolerance
        ):
            continue
        by_parent[left.parent_id].append(
            (vote.value, top_id, bottom_id, vote.error)
        )

    proposals: list[RewriteProposal] = []
    seen_targets: set[tuple[str, ...]] = set()
    group_index = 0
    for parent_id, parent_votes in sorted(by_parent.items()):
        axis_clusters: list[list[tuple[float, str, str, float]]] = []
        for record in sorted(
            parent_votes,
            key=lambda item: (item[0], item[1], item[2]),
        ):
            if not axis_clusters:
                axis_clusters.append([record])
                continue
            center = float(
                np.median([item[0] for item in axis_clusters[-1]])
            )
            if abs(record[0] - center) <= geometry_tolerance:
                axis_clusters[-1].append(record)
            else:
                axis_clusters.append([record])

        for cluster in axis_clusters:
            best_by_source: dict[
                str,
                tuple[float, str, str, float],
            ] = {}
            for record in cluster:
                incumbent = best_by_source.get(record[1])
                if incumbent is None or (record[3], record[2]) < (
                    incumbent[3],
                    incumbent[2],
                ):
                    best_by_source[record[1]] = record
            records = list(best_by_source.values())
            if len(records) < 3:
                continue

            for seed in records:
                seed_path = path_cache[seed[1]]
                compatible = []
                for record in records:
                    translation, error = _translation_alignment(
                        seed_path,
                        path_cache[record[1]],
                    )
                    if error <= geometry_tolerance:
                        compatible.append((record, translation, error))
                if len(compatible) < 3:
                    continue
                compatible.sort(
                    key=lambda item: (
                        float(np.mean(path_cache[item[0][1]][:, 0])),
                        item[0][1],
                    )
                )
                template_path = path_cache[compatible[0][0][1]]
                aligned = []
                for record, _, reflection_error in compatible:
                    translation, geometry_error = _translation_alignment(
                        template_path,
                        path_cache[record[1]],
                    )
                    aligned.append(
                        (
                            record,
                            translation,
                            max(reflection_error, geometry_error),
                        )
                    )
                translations = np.asarray(
                    [item[1] for item in aligned],
                    dtype=np.float64,
                )
                indices = np.arange(len(aligned), dtype=np.float64)
                centered = indices - float(np.mean(indices))
                denominator = float(centered @ centered)
                displacement = (
                    centered[:, None]
                    * (
                        translations
                        - np.mean(translations, axis=0)
                    )
                ).sum(axis=0) / max(denominator, 1e-12)
                if (
                    abs(float(displacement[0]))
                    <= 2.0 * position_tolerance
                    or abs(float(displacement[1]))
                    > 2.0 * position_tolerance
                ):
                    continue
                displacement[1] = 0.0
                translation_origin = (
                    np.mean(translations, axis=0)
                    - float(np.mean(indices)) * displacement
                )
                expected = (
                    translation_origin[None, :]
                    + indices[:, None] * displacement[None, :]
                )
                residuals = translations - expected
                dominant_error = float(
                    np.max(np.abs(residuals[:, 0]))
                )
                cross_axis_error = float(
                    np.max(np.abs(residuals[:, 1]))
                )
                if (
                    dominant_error > position_tolerance
                    or cross_axis_error > 2.0 * position_tolerance
                ):
                    continue
                source_ids = tuple(item[0][1] for item in aligned)
                if source_ids in seen_targets:
                    continue
                seen_targets.add(source_ids)
                template_info = info_by_node[source_ids[0]]
                template_instance = state.instances[
                    template_info.instance_id
                ]
                template_position = np.asarray(
                    (
                        template_instance.transform.tx
                        + template_instance.transform.residual_dx,
                        template_instance.transform.ty
                        + template_instance.transform.residual_dy,
                    ),
                    dtype=np.float64,
                )
                origin = template_position + translation_origin
                axis_value = float(
                    np.median([item[0][0] for item in aligned])
                )
                fit_error = max(
                    dominant_error,
                    cross_axis_error,
                    max(item[2] for item in aligned),
                    max(item[0][3] for item in aligned),
                )
                confidence = exp(
                    -fit_error
                    / max(geometry_tolerance, position_tolerance, 1e-8)
                )
                proposals.append(
                    RewriteProposal(
                        f"reflection_pair_run:{group_index:04d}",
                        "repeat",
                        source_ids,
                        cheap_score=confidence,
                        metadata={
                            "count": len(source_ids),
                            "origin": origin.tolist(),
                            "displacement": displacement.tolist(),
                            "position_tolerance": position_tolerance,
                            "cross_axis_tolerance": (
                                2.0 * position_tolerance
                            ),
                            "geometry_tolerance": geometry_tolerance,
                            "fit_error": fit_error,
                            "relation_confidence": confidence,
                            "support_gain": float(len(source_ids)),
                            "axis_snapped": True,
                            "reflection_pair_fallback": True,
                            "reflection_axis": "horizontal",
                            "reflection_value": axis_value,
                            "normalize_source_geometry": True,
                            "source_geometry_error": max(
                                item[2] for item in aligned
                            ),
                        },
                    )
                )
                group_index += 1
    return proposals


def _rotate_array(values: np.ndarray, turns: int) -> np.ndarray:
    result = values
    for _ in range(turns % 4):
        result = np.stack((-result[..., 1], result[..., 0]), axis=-1)
    return result


def _vote_rotation(
    left: np.ndarray,
    right: np.ndarray,
    turns: int,
) -> tuple[np.ndarray, float]:
    rotated = _rotate_array(left, turns)
    difference = right - rotated
    if turns % 4 == 1:
        centers = np.stack(
            (
                0.5 * (difference[:, 0] - difference[:, 1]),
                0.5 * (difference[:, 0] + difference[:, 1]),
            ),
            axis=-1,
        )
    elif turns % 4 == 2:
        centers = difference / 2.0
    elif turns % 4 == 3:
        centers = np.stack(
            (
                0.5 * (difference[:, 0] + difference[:, 1]),
                0.5 * (-difference[:, 0] + difference[:, 1]),
            ),
            axis=-1,
        )
    else:
        raise ValueError("rotation vote requires a non-zero quarter-turn")
    center = np.median(centers, axis=0)
    predicted = _rotate_array(left - center, turns) + center
    error = float(np.max(_row_norms(predicted - right)))
    return center, error


def detect_rotation_votes(
    state: ProgramState, *, geometry_tolerance: float = 0.015
) -> list[RotationVote]:
    votes: list[RotationVote] = []
    infos = _leaf_infos(state)
    for left, right in combinations(infos, 2):
        if left.parent_id != right.parent_id or not _prototypes_geometrically_compatible(
            state, left, right
        ):
            continue
        if len(state.prototypes[left.prototype_id].directions) < 2:
            continue
        left_points = _path_points(state, left.node_id)
        right_points = _path_points(state, right.node_id)
        if left_points.shape != right_points.shape:
            continue
        for turns in (1, 2, 3):
            best = None
            for reversed_correspondence, target in ((False, right_points), (True, right_points[::-1])):
                center, error = _vote_rotation(left_points, target, turns)
                if best is None or error < best[1]:
                    best = (center, error, reversed_correspondence)
            assert best is not None
            if best[1] <= geometry_tolerance:
                votes.append(
                    RotationVote(
                        left.node_id,
                        right.node_id,
                        turns,
                        (float(best[0][0]), float(best[0][1])),
                        float(best[1]),
                        bool(best[2]),
                    )
                )
    return votes


def generate_reflect_proposals(
    state: ProgramState, *, geometry_tolerance: float = 0.015
) -> list[RewriteProposal]:
    return [
        RewriteProposal(
            f"reflect:{vote.left_node_id}:{vote.right_node_id}:{vote.axis}",
            "reflect",
            (vote.left_node_id, vote.right_node_id),
            cheap_score=exp(-vote.error / max(geometry_tolerance, 1e-8)),
            metadata={
                "axis": vote.axis,
                "value": vote.value,
                "geometry_tolerance": geometry_tolerance,
                "fit_error": vote.error,
            },
        )
        for vote in detect_reflection_votes(state, geometry_tolerance=geometry_tolerance)
    ]


def _reflected_points(
    points: np.ndarray,
    axis: str,
    value: float,
) -> np.ndarray:
    result = points.copy()
    axis_index = 0 if axis in ("vertical", "x") else 1
    result[:, axis_index] = 2.0 * value - result[:, axis_index]
    return result


def _point_to_segment_distances(
    points: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    segments = ends - starts
    squared_lengths = np.sum(segments * segments, axis=1)
    offsets = points[:, None, :] - starts[None, :, :]
    projection = np.sum(offsets * segments[None, :, :], axis=-1)
    projection /= np.maximum(squared_lengths[None, :], 1e-12)
    projection = np.clip(projection, 0.0, 1.0)
    nearest = (
        starts[None, :, :]
        + projection[..., None] * segments[None, :, :]
    )
    return np.sqrt(np.sum((points[:, None, :] - nearest) ** 2, axis=-1))


def _path_coverage_error(
    target: np.ndarray,
    reference_paths: list[np.ndarray],
) -> float:
    starts = np.concatenate([path[:-1] for path in reference_paths], axis=0)
    ends = np.concatenate([path[1:] for path in reference_paths], axis=0)
    samples = [target]
    if len(target) > 1:
        samples.append(0.5 * (target[:-1] + target[1:]))
    sampled = np.concatenate(samples, axis=0)
    return float(
        np.max(
            np.min(
                _point_to_segment_distances(sampled, starts, ends),
                axis=1,
            )
        )
    )


def _extend_reflected_repeat_span(
    base_path: np.ndarray,
    displacement: np.ndarray,
    source_count: int,
    *,
    axis: str,
    axis_value: float,
    observed_paths: list[np.ndarray],
    geometry_tolerance: float,
    max_extension: int = 4,
) -> tuple[int, int, float]:
    """Extend a partial run while both reflected rows have image support."""

    support_tolerance = 1.5 * geometry_tolerance
    maximum_error = 0.0

    def supported(index: int) -> tuple[bool, float]:
        shifted = base_path + float(index) * displacement
        mirrored = _reflected_points(shifted, axis, axis_value)
        if (
            float(np.min(shifted)) < -geometry_tolerance
            or float(np.max(shifted)) > 1.0 + geometry_tolerance
            or float(np.min(mirrored)) < -geometry_tolerance
            or float(np.max(mirrored)) > 1.0 + geometry_tolerance
        ):
            return False, float("inf")
        error = max(
            _path_coverage_error(shifted, observed_paths),
            _path_coverage_error(mirrored, observed_paths),
        )
        return error <= support_tolerance, error

    first = 0
    for _ in range(max_extension):
        accepted, error = supported(first - 1)
        if not accepted:
            break
        first -= 1
        maximum_error = max(maximum_error, error)

    last = source_count - 1
    for _ in range(max_extension):
        accepted, error = supported(last + 1)
        if not accepted:
            break
        last += 1
        maximum_error = max(maximum_error, error)

    return first, last, maximum_error


def generate_reflected_repeat_proposals(
    state: ProgramState,
    *,
    repeat_proposals: list[RewriteProposal] | None = None,
    position_tolerance: float = 0.015,
    geometry_tolerance: float = 0.015,
) -> list[RewriteProposal]:
    """Lift a supported translation run into Repeat + Reflect(Repeat)."""

    votes = detect_reflection_votes(
        state,
        geometry_tolerance=geometry_tolerance,
    )
    ordinary_repeats = (
        list(repeat_proposals)
        if repeat_proposals is not None
        else detect_repeat_runs(
            state,
            position_tolerance=position_tolerance,
        )
    )
    fallback_repeats = detect_reflection_pair_repeat_runs(
        state,
        votes,
        position_tolerance=position_tolerance,
        geometry_tolerance=geometry_tolerance,
    )
    repeats = [*ordinary_repeats, *fallback_repeats]
    infos = _leaf_infos(state)
    info_by_node = {info.node_id: info for info in infos}
    proposals: list[RewriteProposal] = []
    for repeat in repeats:
        source_ids = tuple(repeat.target_ids)
        source_set = set(source_ids)
        if len(source_ids) < 3 or any(
            node_id not in info_by_node for node_id in source_ids
        ):
            continue
        source_infos = [info_by_node[node_id] for node_id in source_ids]
        parent_id = source_infos[0].parent_id
        if any(info.parent_id != parent_id for info in source_infos):
            continue
        displacement = np.asarray(
            repeat.metadata["displacement"],
            dtype=np.float64,
        )
        for axis in ("horizontal", "vertical"):
            required_axis = repeat.metadata.get("reflection_axis")
            if required_axis is not None and axis != required_axis:
                continue
            # A reflected repeated row runs parallel to its reflection axis.
            normal_index = 1 if axis == "horizontal" else 0
            if abs(float(displacement[normal_index])) > 2.0 * position_tolerance:
                continue
            relevant = []
            for vote in votes:
                if vote.axis != axis:
                    continue
                if vote.left_node_id in source_set and vote.right_node_id not in source_set:
                    relevant.append(
                        (
                            vote.left_node_id,
                            vote.right_node_id,
                            vote.value,
                            vote.error,
                        )
                    )
                elif vote.right_node_id in source_set and vote.left_node_id not in source_set:
                    relevant.append(
                        (
                            vote.right_node_id,
                            vote.left_node_id,
                            vote.value,
                            vote.error,
                        )
                    )
            if not relevant:
                continue
            axis_value = float(np.median([item[2] for item in relevant]))
            relevant = [
                item
                for item in relevant
                if abs(item[2] - axis_value) <= geometry_tolerance
            ]
            matched_sources = {item[0] for item in relevant}
            required_matches = max(2, ceil(0.5 * len(source_ids)))
            if len(matched_sources) < required_matches:
                continue

            source_paths = [
                _path_points(state, node_id) for node_id in source_ids
            ]
            observed_paths = [
                _path_points(state, info.node_id)
                for info in infos
                if info.parent_id == parent_id
            ]
            first_index, last_index, extension_error = (
                _extend_reflected_repeat_span(
                    source_paths[0],
                    displacement,
                    len(source_ids),
                    axis=axis,
                    axis_value=axis_value,
                    observed_paths=observed_paths,
                    geometry_tolerance=geometry_tolerance,
                )
            )
            inferred_source_paths = [
                source_paths[0] + float(index) * displacement
                for index in range(first_index, last_index + 1)
            ]
            reflected_paths = [
                _reflected_points(path, axis, axis_value)
                for path in inferred_source_paths
            ]
            generated_paths = inferred_source_paths + reflected_paths
            evidence: list[tuple[str, float]] = []
            for info in infos:
                if info.parent_id != parent_id or info.node_id in source_set:
                    continue
                target = _path_points(state, info.node_id)
                coverage_error = _path_coverage_error(
                    target,
                    generated_paths,
                )
                if coverage_error <= 1.5 * geometry_tolerance:
                    evidence.append((info.node_id, coverage_error))
            evidence_ids = tuple(
                node_id
                for node_id, _ in sorted(evidence)
            )
            superseded: list[tuple[str, float]] = []
            parent = state.nodes[parent_id]
            for child_id in parent.children:
                if child_id in source_set or child_id in evidence_ids:
                    continue
                child = state.nodes[child_id]
                if child.node_type is not NodeType.REFLECT:
                    continue
                child_paths = [
                    np.asarray(
                        [(point.x, point.y) for point in path.points],
                        dtype=np.float64,
                    )
                    for path in execute_program(state, root_id=child_id)
                ]
                if not child_paths:
                    continue
                coverage_error = max(
                    _path_coverage_error(path, generated_paths)
                    for path in child_paths
                )
                if coverage_error <= 1.5 * geometry_tolerance:
                    superseded.append((child_id, coverage_error))
            direct_evidence = {item[1] for item in relevant}
            if (
                len(direct_evidence.intersection(evidence_ids))
                < required_matches
            ):
                continue
            fit_error = max(
                float(repeat.metadata.get("fit_error", 0.0)),
                max(item[3] for item in relevant),
                max((error for _, error in evidence), default=0.0),
                max((error for _, error in superseded), default=0.0),
                extension_error,
            )
            observed_origin = np.asarray(
                repeat.metadata["origin"],
                dtype=np.float64,
            )
            inferred_origin = (
                observed_origin + float(first_index) * displacement
            )
            repeat_count = last_index - first_index + 1
            proposals.append(
                RewriteProposal(
                    (
                        f"reflected_repeat:{repeat.proposal_id}:"
                        f"{axis}:{len(evidence_ids)}"
                    ),
                    "reflected_repeat",
                    source_ids + evidence_ids,
                    cheap_score=exp(
                        -fit_error / max(geometry_tolerance, 1e-8)
                    ),
                    metadata={
                        "source_count": len(source_ids),
                        "count": repeat_count,
                        "source_index_offset": -first_index,
                        "observed_origin": observed_origin.tolist(),
                        "origin": inferred_origin.tolist(),
                        "displacement": list(
                            repeat.metadata["displacement"]
                        ),
                        "axis": axis,
                        "value": axis_value,
                        "position_tolerance": position_tolerance,
                        "cross_axis_tolerance": repeat.metadata.get(
                            "cross_axis_tolerance",
                            position_tolerance,
                        ),
                        "geometry_tolerance": geometry_tolerance,
                        "fit_error": fit_error,
                        "matched_source_count": len(matched_sources),
                        "absorbed_evidence_count": len(evidence_ids),
                        "superseded_node_ids": [
                            node_id for node_id, _ in superseded
                        ],
                        "normalize_source_geometry": bool(
                            repeat.metadata.get(
                                "normalize_source_geometry",
                                False,
                            )
                        ),
                        "source_geometry_error": float(
                            repeat.metadata.get(
                                "source_geometry_error",
                                0.0,
                            )
                        ),
                        "expected_parameter_reduction": float(
                            max(0, 4 * (repeat_count - 1))
                        ),
                    },
                )
            )
    return proposals


def generate_rotation_proposals(
    state: ProgramState, *, geometry_tolerance: float = 0.015
) -> list[RewriteProposal]:
    votes = detect_rotation_votes(state, geometry_tolerance=geometry_tolerance)
    proposals: list[RewriteProposal] = [
        RewriteProposal(
            f"rotate:{vote.left_node_id}:{vote.right_node_id}:q{vote.quarter_turns}",
            "rotate",
            (vote.left_node_id, vote.right_node_id),
            cheap_score=exp(-vote.error / max(geometry_tolerance, 1e-8)),
            metadata={
                "center": list(vote.center),
                "step_quarter_turns": vote.quarter_turns,
                "geometry_tolerance": geometry_tolerance,
                "fit_error": vote.error,
                "ambiguous_correspondence": vote.reversed_correspondence,
            },
        )
        for vote in votes
    ]

    groups: dict[tuple[str, bool], list[_LeafInfo]] = defaultdict(list)
    for info in _leaf_infos(state):
        groups[(info.parent_id, info.reflected)].append(info)
    vote_lookup = {}
    for vote in votes:
        vote_lookup[(vote.left_node_id, vote.right_node_id, vote.quarter_turns)] = vote
        reverse_turns = (-vote.quarter_turns) % 4
        vote_lookup[(vote.right_node_id, vote.left_node_id, reverse_turns)] = RotationVote(
            vote.right_node_id,
            vote.left_node_id,
            reverse_turns,
            vote.center,
            vote.error,
            vote.reversed_correspondence,
        )
    for group_index, infos in enumerate(groups.values()):
        buckets = _merge_geometrically_compatible_buckets(state, infos)
        for merged_index, infos in enumerate(buckets):
            if not 3 <= len(infos) <= 4:
                continue
            base = min(
                infos,
                key=lambda info: (info.quarter_turns, info.node_id),
            )
            relative: dict[int, _LeafInfo] = {0: base}
            centers = []
            errors = []
            for info in infos:
                if info is base:
                    continue
                turns = (info.quarter_turns - base.quarter_turns) % 4
                vote = vote_lookup.get((base.node_id, info.node_id, turns))
                if vote is None:
                    # combinations may have stored the opposite node order.
                    continue
                relative[turns] = info
                centers.append(np.asarray(vote.center))
                errors.append(vote.error)
            for step in (1, 2, 3):
                sequence = [(index * step) % 4 for index in range(len(infos))]
                if (
                    len(set(sequence)) != len(infos)
                    or not all(turn in relative for turn in sequence)
                ):
                    continue
                center = np.median(np.stack(centers), axis=0)
                center_spread = max(
                    hypot(
                        float(value[0] - center[0]),
                        float(value[1] - center[1]),
                    )
                    for value in centers
                )
                error = max(errors + [center_spread])
                if error > geometry_tolerance:
                    continue
                proposals.append(
                    RewriteProposal(
                        (
                            f"rotate_repeat:{group_index:04d}:"
                            f"{merged_index:04d}:q{step}"
                        ),
                        "rotate_repeat",
                        tuple(relative[turn].node_id for turn in sequence),
                        cheap_score=exp(
                            -error / max(geometry_tolerance, 1e-8)
                        ),
                        metadata={
                            "center": center.tolist(),
                            "step_quarter_turns": step,
                            "geometry_tolerance": geometry_tolerance,
                            "fit_error": error,
                        },
                    )
                )
                break
    return proposals


def generate_m4_proposals(
    state: ProgramState,
    *,
    include_m3: bool = True,
    position_tolerance: float = 0.015,
    geometry_tolerance: float = 0.015,
) -> list[RewriteProposal]:
    repeat_proposals = detect_repeat_runs(
        state,
        position_tolerance=position_tolerance,
    )
    proposals = (
        (generate_m3_proposals(state) if include_m3 else [])
        + repeat_proposals
        + detect_grid_repeat_proposals(
            state,
            position_tolerance=position_tolerance,
        )
        + generate_reflect_proposals(state, geometry_tolerance=geometry_tolerance)
        + generate_reflected_repeat_proposals(
            state,
            repeat_proposals=repeat_proposals,
            position_tolerance=position_tolerance,
            geometry_tolerance=geometry_tolerance,
        )
        + generate_rotation_proposals(state, geometry_tolerance=geometry_tolerance)
    )
    unique = {proposal.proposal_id: proposal for proposal in proposals}
    return sorted(unique.values(), key=lambda proposal: (-proposal.cheap_score, proposal.proposal_id))
