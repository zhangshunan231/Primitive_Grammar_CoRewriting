"""Reflection and quarter-turn rotation rewrites."""

from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
from math import hypot

import numpy as np
from scipy.optimize import linear_sum_assignment

from keyfret.program.canonicalize import canonicalize_program
from keyfret.program.executor import execute_program
from keyfret.program.types import InstanceTransform, NodeType, PrimitiveInstance, ProgramNode, ProgramState
from keyfret.rewrite.base import RewriteOperator, RewriteProposal
from keyfret.rewrite.proposals import prototypes_geometrically_compatible
from keyfret.rewrite.utils import (
    parent_map,
    remove_unreachable_nodes,
    replace_sibling_set_with_node,
    resolve_node_id,
    unique_id,
)


def _linear_transform(transform: InstanceTransform) -> tuple[tuple[int, int], tuple[int, int]]:
    columns = []
    for original_x, original_y in ((1, 0), (0, 1)):
        x, y = original_x, original_y
        if transform.reflected:
            x = -x
        for _ in range(transform.quarter_turns % 4):
            x, y = -y, x
        columns.append((x, y))
    return ((columns[0][0], columns[1][0]), (columns[0][1], columns[1][1]))


def _matmul(left, right):
    return tuple(
        tuple(sum(left[row][k] * right[k][column] for k in range(2)) for column in range(2))
        for row in range(2)
    )


def _matvec(matrix, vector):
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1],
    )


def _decompose_matrix(matrix) -> tuple[int, bool]:
    for reflected in (False, True):
        for turns in range(4):
            candidate = _linear_transform(InstanceTransform(0.0, 0.0, turns, reflected))
            if candidate == matrix:
                return turns, reflected
    raise ValueError("matrix is not a supported discrete transform")


def _rotate_points(points: np.ndarray, center: np.ndarray, turns: int) -> np.ndarray:
    result = points - center
    for _ in range(turns % 4):
        result = np.stack((-result[:, 1], result[:, 0]), axis=-1)
    return result + center


def _reflection_path_error(
    state: ProgramState,
    source_id: str,
    target_id: str,
    axis: str,
    value: float,
) -> float:
    """Return the worst optimally matched path error after reflection."""

    source_paths = execute_program(state, root_id=source_id)
    target_paths = execute_program(state, root_id=target_id)
    if not source_paths or len(source_paths) != len(target_paths):
        return float("inf")
    costs = np.full((len(source_paths), len(target_paths)), float("inf"))
    for source_index, source in enumerate(source_paths):
        reflected = np.asarray([(point.x, point.y) for point in source.points])
        if axis == "vertical":
            reflected[:, 0] = 2.0 * value - reflected[:, 0]
        else:
            reflected[:, 1] = 2.0 * value - reflected[:, 1]
        for target_index, target in enumerate(target_paths):
            target_points = np.asarray([(point.x, point.y) for point in target.points])
            if reflected.shape != target_points.shape:
                continue
            costs[source_index, target_index] = min(
                float(np.max(np.linalg.norm(reflected - target_points, axis=1))),
                float(np.max(np.linalg.norm(reflected - target_points[::-1], axis=1))),
            )
    rows, columns = linear_sum_assignment(costs)
    selected = costs[rows, columns]
    return float(np.max(selected)) if np.all(np.isfinite(selected)) else float("inf")


def _subtree_axis_center(state: ProgramState, node_id: str, axis: str) -> float:
    coordinate = 0 if axis == "vertical" else 1
    values = [
        (point.x, point.y)[coordinate]
        for path in execute_program(state, root_id=node_id)
        for point in path.points
    ]
    return 0.5 * (min(values) + max(values))


def _factor_lane_descriptor(
    state: ProgramState,
    node_id: str,
) -> tuple[str, str, str] | None:
    """Return (kind, leaf node, instance) for a supported final lane."""

    node = state.nodes[node_id]
    if node.node_type is NodeType.INSTANCE:
        return ("instance", node_id, str(node.params["instance_id"]))
    if node.node_type is not NodeType.REPEAT or len(node.children) != 1:
        return None
    leaf_id = node.children[0]
    leaf = state.nodes[leaf_id]
    if leaf.node_type is not NodeType.INSTANCE:
        return None
    return ("repeat", leaf_id, str(leaf.params["instance_id"]))


def _factor_reflection_pair(
    state: ProgramState,
    *,
    source_id: str,
    target_id: str,
    source_leaf_id: str,
    source_instance_id: str,
    axis: str,
    value: float,
    geometry_error: float,
) -> ProgramState:
    """Replace one mirrored lane by Reflect applied to the shared source lane."""

    result = deepcopy(state)
    source_node = result.nodes[source_id]
    inner_instance_id = unique_id(result.nodes, f"{target_id}_reflect_source")
    result.nodes[inner_instance_id] = ProgramNode(
        inner_instance_id,
        NodeType.INSTANCE,
        (),
        {"instance_id": source_instance_id},
    )
    if source_node.node_type is NodeType.REPEAT:
        # Factor two parallel lanes by moving reflection inside the repeated
        # unit: Compose(Repeat(A), Repeat(B)) becomes
        # Repeat(Group(A, Reflect(A))).  This preserves the local reflection
        # axis and avoids the raster-equivalent but structurally different
        # interpretation Reflect(Repeat(A)) about the global lane center.
        result.nodes[target_id] = ProgramNode(
            target_id,
            NodeType.REFLECT,
            (inner_instance_id,),
            {"axis": axis, "value": float(value)},
        )
        pair_id = unique_id(result.nodes, f"{source_id}_reflected_unit")
        result.nodes[pair_id] = ProgramNode(
            pair_id,
            NodeType.GROUP,
            (source_leaf_id, target_id),
            {},
        )
        result.nodes[source_id] = ProgramNode(
            source_id,
            NodeType.REPEAT,
            (pair_id,),
            dict(source_node.params),
        )
        for parent_id, parent in list(result.nodes.items()):
            if parent_id in {source_id, target_id, pair_id}:
                continue
            if source_id not in parent.children or target_id not in parent.children:
                continue
            result.nodes[parent_id] = ProgramNode(
                parent_id,
                parent.node_type,
                tuple(
                    child_id
                    for child_id in parent.children
                    if child_id != target_id
                ),
                dict(parent.params),
            )
            break
    else:
        result.nodes[target_id] = ProgramNode(
            target_id,
            NodeType.REFLECT,
            (inner_instance_id,),
            {"axis": axis, "value": float(value)},
        )
    result.energy = None
    result.loss_terms = {}
    result.parent_state_id = state.structural_signature
    result.rewrite_record = {
        "rewrite_type": "final_reflect_factoring",
        "target_ids": [source_id, target_id],
        "axis": axis,
        "value": float(value),
        "geometry_error": float(geometry_error),
        "rendering_preserving": geometry_error <= 1e-8,
    }
    result = canonicalize_program(result)
    result.active_cover_ids.intersection_update(result.instances)
    return result


def generate_final_reflect_factorings(
    state: ProgramState,
    *,
    skip_infeasible: bool = False,
    geometry_tolerance: float = 0.020,
    minimum_axis_separation: float = 0.020,
) -> list[ProgramState]:
    """Lift raster-equivalent sibling lanes into explicit Reflect controls.

    This final normalization is deliberately narrow: both lanes must be
    either instance leaves or Repeat(instance), use the same prototype, and
    agree under a fitted horizontal or vertical reflection.  The caller still
    rescoring candidates against the raster provides the final equivalence
    gate.
    """

    candidates: list[ProgramState] = []
    seen: set[str] = set()
    for parent in state.nodes.values():
        if parent.node_type not in (NodeType.COMPOSE, NodeType.GROUP):
            continue
        descriptors = [
            (child_id, _factor_lane_descriptor(state, child_id))
            for child_id in parent.children
        ]
        descriptors = [(child_id, item) for child_id, item in descriptors if item]
        for left_index, (left_id, left) in enumerate(descriptors):
            assert left is not None
            for right_id, right in descriptors[left_index + 1 :]:
                assert right is not None
                left_kind, left_leaf, left_instance_id = left
                right_kind, right_leaf, right_instance_id = right
                if left_kind != right_kind:
                    continue
                # Do not promote an incidental mirrored pair selected from a
                # large flat Compose.  Direct instance factoring must explain
                # the complete local group; larger structures first need an
                # explicit binary group or two supported Repeat lanes.
                if left_kind == "instance" and len(parent.children) != 2:
                    continue
                left_instance = state.instances[left_instance_id]
                right_instance = state.instances[right_instance_id]
                if left_instance.prototype_id != right_instance.prototype_id:
                    continue
                if left_kind == "repeat":
                    left_repeat = state.nodes[left_id]
                    right_repeat = state.nodes[right_id]
                    if int(left_repeat.params["count"]) != int(right_repeat.params["count"]):
                        continue
                    left_displacement = np.asarray(
                        left_repeat.params["displacement"],
                        dtype=np.float64,
                    )
                    right_displacement = np.asarray(
                        right_repeat.params["displacement"],
                        dtype=np.float64,
                    )
                    if float(np.linalg.norm(left_displacement - right_displacement)) > geometry_tolerance:
                        continue

                # Prefer the unreflected local instance as the shared source;
                # stable node IDs break otherwise equivalent ties.
                ordered = [
                    (
                        left_id,
                        left_leaf,
                        left_instance_id,
                        left_instance.transform.reflected,
                    ),
                    (
                        right_id,
                        right_leaf,
                        right_instance_id,
                        right_instance.transform.reflected,
                    ),
                ]
                ordered.sort(key=lambda item: (item[3], item[0]))
                source_id, source_leaf, source_instance_id, _ = ordered[0]
                target_id, _, _, _ = ordered[1]

                best: tuple[float, str, float] | None = None
                comparison_source_id = (
                    source_leaf if left_kind == "repeat" else source_id
                )
                comparison_target_id = (
                    (
                        right_leaf
                        if target_id == right_id
                        else left_leaf
                    )
                    if left_kind == "repeat"
                    else target_id
                )
                for axis in ("vertical", "horizontal"):
                    source_center = _subtree_axis_center(
                        state,
                        comparison_source_id,
                        axis,
                    )
                    target_center = _subtree_axis_center(
                        state,
                        comparison_target_id,
                        axis,
                    )
                    if abs(source_center - target_center) < minimum_axis_separation:
                        continue
                    value = 0.5 * (source_center + target_center)
                    try:
                        error = _reflection_path_error(
                            state,
                            comparison_source_id,
                            comparison_target_id,
                            axis,
                            value,
                        )
                    except ValueError as exc:
                        if not skip_infeasible or str(exc) != "cost matrix is infeasible":
                            raise
                        error = float("inf")
                    candidate = (error, axis, value)
                    if best is None or candidate < best:
                        best = candidate
                if best is None or best[0] > geometry_tolerance:
                    continue
                factored = _factor_reflection_pair(
                    state,
                    source_id=source_id,
                    target_id=target_id,
                    source_leaf_id=source_leaf,
                    source_instance_id=source_instance_id,
                    axis=best[1],
                    value=best[2],
                    geometry_error=best[0],
                )
                signature = factored.structural_signature or ""
                if signature not in seen:
                    seen.add(signature)
                    candidates.append(factored)
    return candidates


def generate_final_rotate_factorings(
    state: ProgramState,
    *,
    geometry_tolerance: float = 0.020,
) -> list[ProgramState]:
    """Complete a three-quarter RotateRepeat with its residual fourth leaf."""

    candidates: list[ProgramState] = []
    seen: set[str] = set()
    for parent in state.nodes.values():
        if (
            parent.node_type not in (NodeType.COMPOSE, NodeType.GROUP)
            or len(parent.children) != 2
        ):
            continue
        for rotate_id, residual_id in (
            (parent.children[0], parent.children[1]),
            (parent.children[1], parent.children[0]),
        ):
            rotate = state.nodes[rotate_id]
            residual = state.nodes[residual_id]
            if (
                rotate.node_type is not NodeType.ROTATE_REPEAT
                or int(rotate.params.get("count", 0)) != 3
                or len(rotate.children) != 1
                or residual.node_type is not NodeType.INSTANCE
            ):
                continue
            source_id = rotate.children[0]
            if state.nodes[source_id].node_type is not NodeType.INSTANCE:
                continue
            step = int(rotate.params.get("step_quarter_turns", 0)) % 4
            if step not in (1, 3):
                continue
            center = np.asarray(rotate.params.get("center", ()), dtype=np.float64)
            if center.shape != (2,):
                continue
            source_paths = execute_program(state, root_id=source_id)
            residual_paths = execute_program(state, root_id=residual_id)
            if len(source_paths) != 1 or len(residual_paths) != 1:
                continue
            source_points = np.asarray(
                [(point.x, point.y) for point in source_paths[0].points]
            )
            residual_points = np.asarray(
                [(point.x, point.y) for point in residual_paths[0].points]
            )
            if source_points.shape != residual_points.shape:
                continue
            expected = _rotate_points(source_points, center, 3 * step)
            geometry_error = min(
                float(np.max(np.linalg.norm(expected - residual_points, axis=1))),
                float(np.max(np.linalg.norm(expected - residual_points[::-1], axis=1))),
            )
            if geometry_error > geometry_tolerance:
                continue

            result = deepcopy(state)
            result.nodes[parent.id] = ProgramNode(
                parent.id,
                NodeType.ROTATE_REPEAT,
                (source_id,),
                {
                    "count": 4,
                    "center": [float(center[0]), float(center[1])],
                    "step_quarter_turns": step,
                },
            )
            source_instance_id = str(
                result.nodes[source_id].params["instance_id"]
            )
            residual_instance_id = str(
                result.nodes[residual_id].params["instance_id"]
            )
            source_instance = result.instances[source_instance_id]
            residual_instance = result.instances[residual_instance_id]
            result.instances[source_instance_id] = PrimitiveInstance(
                source_instance.id,
                source_instance.prototype_id,
                source_instance.transform,
                tuple(
                    dict.fromkeys(
                        source_instance.source_support_ids
                        + residual_instance.source_support_ids
                    )
                ),
                source_instance.boundary_truncated or residual_instance.boundary_truncated,
                tuple(dict.fromkeys(source_instance.boundary_sides + residual_instance.boundary_sides)),
                source_instance.visible_segment_range,
                source_instance.boundary_touching or residual_instance.boundary_touching,
            )
            remove_unreachable_nodes(result)
            result.energy = None
            result.loss_terms = {}
            result.parent_state_id = state.structural_signature
            result.rewrite_record = {
                "rewrite_type": "final_rotate_factoring",
                "target_ids": [rotate_id, residual_id],
                "geometry_error": geometry_error,
                "rendering_preserving": geometry_error <= 1e-8,
            }
            result = canonicalize_program(result)
            result.active_cover_ids.intersection_update(result.instances)
            signature = result.structural_signature or ""
            if signature not in seen:
                seen.add(signature)
                candidates.append(result)
    return candidates


class ReflectOperator(RewriteOperator):
    rewrite_type = "reflect"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if len(proposal.target_ids) != 2:
            return ["reflect requires ordered reference and mirrored instance targets"]
        node_ids = [resolve_node_id(state, target) for target in proposal.target_ids]
        if any(node_id is None for node_id in node_ids):
            return ["both reflect targets must resolve to nodes"]
        reference_id, target_id = (node_id for node_id in node_ids if node_id)
        if any(state.nodes[node_id].node_type is not NodeType.INSTANCE for node_id in (reference_id, target_id)):
            return ["reflect targets must be instance leaves"]
        parents = parent_map(state)
        if parents.get(reference_id) is None or parents.get(reference_id) != parents.get(target_id):
            return ["reflect targets must be siblings"]
        axis = proposal.metadata.get("axis")
        if axis not in ("vertical", "horizontal", "x", "y"):
            return ["reflection axis must be vertical or horizontal"]
        value = proposal.metadata.get("value")
        if not isinstance(value, (int, float)):
            return ["reflection axis value must be numeric"]
        reference = execute_program(state, root_id=reference_id)[0]
        target = execute_program(state, root_id=target_id)[0]
        if len(reference.points) != len(target.points):
            return ["reflected paths must have corresponding vertex counts"]
        reflected = np.asarray([(point.x, point.y) for point in reference.points])
        if axis in ("vertical", "x"):
            reflected[:, 0] = 2.0 * float(value) - reflected[:, 0]
        else:
            reflected[:, 1] = 2.0 * float(value) - reflected[:, 1]
        target_points = np.asarray([(point.x, point.y) for point in target.points])
        error = min(
            float(np.max(np.sqrt(np.sum((reflected - target_points) ** 2, axis=1)))),
            float(np.max(np.sqrt(np.sum((reflected - target_points[::-1]) ** 2, axis=1)))),
        )
        if error > float(proposal.metadata.get("geometry_tolerance", 0.015)):
            return ["paths do not agree under the proposed reflection"]
        return []

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        reference_id = resolve_node_id(result, proposal.target_ids[0])
        target_id = resolve_node_id(result, proposal.target_ids[1])
        assert reference_id is not None and target_id is not None
        target_node = result.nodes[target_id]
        instance_id = target_node.params["instance_id"]
        instance = result.instances[instance_id]
        axis = str(proposal.metadata["axis"])
        value = float(proposal.metadata["value"])
        reflection_matrix = (
            ((-1, 0), (0, 1))
            if axis in ("vertical", "x")
            else ((1, 0), (0, -1))
        )
        reflection_offset = (
            (2.0 * value, 0.0)
            if axis in ("vertical", "x")
            else (0.0, 2.0 * value)
        )
        target_matrix = _linear_transform(instance.transform)
        inner_matrix = _matmul(reflection_matrix, target_matrix)
        turns, reflected = _decompose_matrix(inner_matrix)
        target_translation = (
            instance.transform.tx + instance.transform.residual_dx,
            instance.transform.ty + instance.transform.residual_dy,
        )
        inner_translation = _matvec(
            reflection_matrix,
            (
                target_translation[0] - reflection_offset[0],
                target_translation[1] - reflection_offset[1],
            ),
        )
        result.instances[instance_id] = replace(
            instance,
            transform=InstanceTransform(
                float(inner_translation[0]),
                float(inner_translation[1]),
                turns,
                reflected,
            ),
        )
        inner_node_id = unique_id(result.nodes, f"{target_id}_reflected_source")
        result.nodes[inner_node_id] = ProgramNode(
            inner_node_id, NodeType.INSTANCE, (), {"instance_id": instance_id}
        )
        result.nodes[target_id] = ProgramNode(
            target_id,
            NodeType.REFLECT,
            (inner_node_id,),
            {"axis": "vertical" if axis in ("vertical", "x") else "horizontal", "value": value},
        )
        return self._finish(
            result,
            proposal,
            affected_ids=(reference_id, target_id, instance_id),
            details={"axis": axis, "value": value, "rendering_preserving": True},
        )


class ReflectedRepeatOperator(RewriteOperator):
    """Recover a repeated row together with its reflected counterpart."""

    rewrite_type = "reflected_repeat"

    def precondition_errors(
        self,
        state: ProgramState,
        proposal: RewriteProposal,
    ) -> list[str]:
        source_count = int(proposal.metadata.get("source_count", 0))
        if source_count < 2 or len(proposal.target_ids) <= source_count:
            return [
                "reflected_repeat requires a repeated source row and "
                "at least one reflected evidence target"
            ]
        node_ids = [
            resolve_node_id(state, target) for target in proposal.target_ids
        ]
        if (
            any(node_id is None for node_id in node_ids)
            or len(set(node_ids)) != len(node_ids)
        ):
            return ["all reflected_repeat targets must resolve to distinct nodes"]
        resolved_ids = [node_id for node_id in node_ids if node_id]
        if any(
            state.nodes[node_id].node_type is not NodeType.INSTANCE
            for node_id in resolved_ids
        ):
            return ["reflected_repeat targets must be instance leaves"]
        parents = parent_map(state)
        if (
            len({parents.get(node_id) for node_id in resolved_ids}) != 1
            or parents.get(resolved_ids[0]) is None
        ):
            return ["reflected_repeat targets must be siblings"]
        source_instances = [
            state.instances[state.nodes[node_id].params["instance_id"]]
            for node_id in resolved_ids[:source_count]
        ]
        normalize_source_geometry = bool(
            proposal.metadata.get("normalize_source_geometry", False)
        )
        if normalize_source_geometry:
            geometry_tolerance = float(
                proposal.metadata.get("geometry_tolerance", 0.015)
            )
            if (
                float(
                    proposal.metadata.get(
                        "source_geometry_error",
                        float("inf"),
                    )
                )
                > geometry_tolerance
            ):
                return [
                    "reflected_repeat source normalization exceeds "
                    "geometry tolerance"
                ]
        else:
            if (
                len(
                    {
                        instance.prototype_id
                        for instance in source_instances
                    }
                )
                != 1
            ):
                return [
                    "reflected_repeat source targets must share one prototype"
                ]
            if len(
                {
                    (
                        instance.transform.quarter_turns % 4,
                        instance.transform.reflected,
                    )
                    for instance in source_instances
                }
            ) != 1:
                return [
                    "reflected_repeat source targets must share one "
                    "discrete transform"
                ]
        axis = proposal.metadata.get("axis")
        if axis not in ("vertical", "horizontal", "x", "y"):
            return ["reflected_repeat axis must be horizontal or vertical"]
        if not isinstance(proposal.metadata.get("value"), (int, float)):
            return ["reflected_repeat axis value must be numeric"]
        displacement = proposal.metadata.get("displacement")
        origin = proposal.metadata.get("origin")
        if not (
            isinstance(displacement, (list, tuple))
            and len(displacement) == 2
            and isinstance(origin, (list, tuple))
            and len(origin) == 2
        ):
            return ["reflected_repeat requires numeric origin and displacement"]
        try:
            dx, dy = (float(value) for value in displacement)
            ox, oy = (float(value) for value in origin)
        except (TypeError, ValueError):
            return ["reflected_repeat requires numeric origin and displacement"]
        if hypot(dx, dy) <= 1e-9:
            return ["reflected_repeat displacement cannot be zero"]
        tolerance = float(proposal.metadata.get("position_tolerance", 0.015))
        cross_axis_tolerance = float(
            proposal.metadata.get("cross_axis_tolerance", tolerance)
        )
        source_index_offset = int(
            proposal.metadata.get("source_index_offset", 0)
        )
        dominant_axis = 0 if abs(dx) >= abs(dy) else 1
        errors = []
        if normalize_source_geometry:
            return errors
        for index, instance in enumerate(source_instances):
            actual = (
                instance.transform.tx + instance.transform.residual_dx,
                instance.transform.ty + instance.transform.residual_dy,
            )
            expected_index = index + source_index_offset
            expected = (
                ox + expected_index * dx,
                oy + expected_index * dy,
            )
            residual = (
                abs(actual[0] - expected[0]),
                abs(actual[1] - expected[1]),
            )
            if (
                residual[dominant_axis] > tolerance
                or residual[1 - dominant_axis] > cross_axis_tolerance
            ):
                errors.append(
                    f"source instance {instance.id!r} is outside repeat tolerance"
                )
        return errors

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        node_ids = [
            resolve_node_id(result, target) for target in proposal.target_ids
        ]
        assert all(node_ids)
        resolved_ids = tuple(node_id for node_id in node_ids if node_id)
        source_count = int(proposal.metadata["source_count"])
        source_node_ids = resolved_ids[:source_count]
        evidence_node_ids = resolved_ids[source_count:]
        source_instance_ids = [
            result.nodes[node_id].params["instance_id"]
            for node_id in source_node_ids
        ]
        evidence_instance_ids = [
            result.nodes[node_id].params["instance_id"]
            for node_id in evidence_node_ids
        ]
        evidence_instances = [
            result.instances[instance_id] for instance_id in evidence_instance_ids
        ]
        origin = [float(value) for value in proposal.metadata["origin"]]
        observed_origin = [
            float(value)
            for value in proposal.metadata.get("observed_origin", origin)
        ]
        displacement = [
            float(value) for value in proposal.metadata["displacement"]
        ]
        repeat_count = int(
            proposal.metadata.get("count", source_count)
        )
        axis = str(proposal.metadata["axis"])
        value = float(proposal.metadata["value"])
        normalize_source_geometry = bool(
            proposal.metadata.get("normalize_source_geometry", False)
        )
        if normalize_source_geometry:
            template = result.instances[source_instance_ids[0]]
            for index, instance_id in enumerate(source_instance_ids):
                instance = result.instances[instance_id]
                result.instances[instance_id] = PrimitiveInstance(
                    instance.id,
                    template.prototype_id,
                    replace(
                        template.transform,
                        tx=observed_origin[0]
                        + index * displacement[0],
                        ty=observed_origin[1]
                        + index * displacement[1],
                        residual_dx=0.0,
                        residual_dy=0.0,
                    ),
                    instance.source_support_ids,
                    instance.boundary_truncated,
                    instance.boundary_sides,
                    instance.visible_segment_range,
                    instance.boundary_touching,
                )

        # Reuse the ordinary Repeat fitting path so connected motifs receive
        # the same endpoint-closure projection as a standalone Repeat.
        from keyfret.rewrite.repeat import RepeatOperator

        internal_repeat = RewriteProposal(
            f"{proposal.proposal_id}:source_repeat",
            "repeat",
            source_node_ids,
            proposal.cheap_score,
            {
                "count": source_count,
                "origin": observed_origin,
                "displacement": displacement,
                "position_tolerance": proposal.metadata.get(
                    "position_tolerance",
                    0.015,
                ),
                "cross_axis_tolerance": proposal.metadata.get(
                    "cross_axis_tolerance",
                    proposal.metadata.get("position_tolerance", 0.015),
                ),
                "fit_error": proposal.metadata.get("fit_error", 0.0),
            },
        )
        result = RepeatOperator().apply(result, internal_repeat)
        result.primitive_graph_version = state.primitive_graph_version
        result.search_depth = state.search_depth
        result.parent_state_id = state.parent_state_id
        result.rewrite_record = state.rewrite_record

        base_node_id = source_node_ids[0]
        base_instance_id = result.nodes[base_node_id].params["instance_id"]
        base = result.instances[base_instance_id]
        parents = parent_map(result)
        source_repeat_id = parents[base_node_id]
        source_repeat = result.nodes[source_repeat_id]
        if source_repeat.node_type is not NodeType.REPEAT:
            raise ValueError("internal reflected_repeat source did not form Repeat")
        if repeat_count != source_count or observed_origin != origin:
            result.instances[base.id] = replace(
                base,
                transform=replace(
                    base.transform,
                    tx=origin[0],
                    ty=origin[1],
                    residual_dx=0.0,
                    residual_dy=0.0,
                ),
            )
            base = result.instances[base.id]
            result.nodes[source_repeat_id] = ProgramNode(
                source_repeat.id,
                source_repeat.node_type,
                source_repeat.children,
                {
                    **source_repeat.params,
                    "count": repeat_count,
                    "origin": list(origin),
                },
            )
            source_repeat = result.nodes[source_repeat_id]
        parent_id = parents[source_repeat_id]
        parent = result.nodes[parent_id]
        superseded_node_ids = tuple(
            node_id
            for node_id in proposal.metadata.get(
                "superseded_node_ids",
                (),
            )
            if node_id in result.nodes
            and parent_map(result).get(node_id) == parent_id
        )
        reflected_instance_id = unique_id(
            result.instances,
            f"{base.id}_reflected_source",
        )
        reflected_support = tuple(
            dict.fromkeys(
                support_id
                for instance in evidence_instances
                for support_id in instance.source_support_ids
            )
        )
        result.instances[reflected_instance_id] = PrimitiveInstance(
            reflected_instance_id,
            base.prototype_id,
            base.transform,
            reflected_support,
            base.boundary_truncated,
            base.boundary_sides,
            base.visible_segment_range,
            base.boundary_touching,
        )
        reflected_instance_node_id = unique_id(
            result.nodes,
            "node_reflected_repeat_source",
        )
        result.nodes[reflected_instance_node_id] = ProgramNode(
            reflected_instance_node_id,
            NodeType.INSTANCE,
            (),
            {"instance_id": reflected_instance_id},
        )
        mirrored_repeat_id = unique_id(
            result.nodes,
            "node_reflected_repeat_mirror_row",
        )
        result.nodes[mirrored_repeat_id] = ProgramNode(
            mirrored_repeat_id,
            NodeType.REPEAT,
            (reflected_instance_node_id,),
            dict(source_repeat.params),
        )
        reflect_id = unique_id(result.nodes, "node_reflected_repeat_reflect")
        result.nodes[reflect_id] = ProgramNode(
            reflect_id,
            NodeType.REFLECT,
            (mirrored_repeat_id,),
            {
                "axis": (
                    "vertical" if axis in ("vertical", "x") else "horizontal"
                ),
                "value": value,
            },
        )
        group_id = unique_id(result.nodes, "node_reflected_repeat_group")
        replacement = ProgramNode(
            group_id,
            NodeType.GROUP,
            (source_repeat_id, reflect_id),
            {},
        )
        targets = {
            source_repeat_id,
            *evidence_node_ids,
            *superseded_node_ids,
        }
        if len(parent.children) == len(targets) and set(parent.children) == targets:
            result.nodes[parent_id] = ProgramNode(
                parent_id,
                replacement.node_type,
                replacement.children,
                dict(replacement.params),
            )
            affected_group_id = parent_id
        else:
            children = list(parent.children)
            first = min(
                children.index(node_id) for node_id in targets
            )
            children = [
                node_id for node_id in children if node_id not in targets
            ]
            children.insert(first, group_id)
            result.nodes[group_id] = replacement
            result.nodes[parent_id] = ProgramNode(
                parent.id,
                parent.node_type,
                tuple(children),
                dict(parent.params),
            )
            affected_group_id = group_id
        for node_id in (*evidence_node_ids, *superseded_node_ids):
            result.nodes.pop(node_id, None)
        remove_unreachable_nodes(result)
        return self._finish(
            result,
            proposal,
            affected_ids=(
                base.id,
                reflected_instance_id,
                source_repeat_id,
                reflect_id,
                affected_group_id,
            ),
            details={
                "count": repeat_count,
                "axis": axis,
                "value": value,
                "origin": origin,
                "displacement": displacement,
                "collapsed_instance_ids": (
                    source_instance_ids[1:] + evidence_instance_ids
                ),
                "superseded_node_ids": list(superseded_node_ids),
                "normalized_source_geometry": normalize_source_geometry,
            },
        )


class RotateRepeatOperator(RewriteOperator):
    rewrite_type = "rotate_repeat"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if not 2 <= len(proposal.target_ids) <= 4:
            return ["rotate_repeat requires 2 to 4 ordered instance targets"]
        node_ids = [resolve_node_id(state, target) for target in proposal.target_ids]
        if any(node_id is None for node_id in node_ids) or len(set(node_ids)) != len(node_ids):
            return ["all rotation targets must resolve to distinct nodes"]
        resolved_ids = [node_id for node_id in node_ids if node_id]
        if any(state.nodes[node_id].node_type is not NodeType.INSTANCE for node_id in resolved_ids):
            return ["rotation targets must be instance leaves"]
        parents = parent_map(state)
        if len({parents.get(node_id) for node_id in resolved_ids}) != 1 or parents.get(resolved_ids[0]) is None:
            return ["rotation targets must be siblings"]
        instances = [state.instances[state.nodes[node_id].params["instance_id"]] for node_id in resolved_ids]
        if not prototypes_geometrically_compatible(
            [state.prototypes[instance.prototype_id] for instance in instances]
        ):
            return ["rotation targets must be geometrically compatible prototypes"]
        center = proposal.metadata.get("center")
        if not (
            isinstance(center, (list, tuple))
            and len(center) == 2
            and all(isinstance(value, (int, float)) for value in center)
        ):
            return ["rotation center must be a numeric pair"]
        step = proposal.metadata.get("step_quarter_turns")
        if not isinstance(step, int) or step % 4 == 0:
            return ["step_quarter_turns must be a non-zero quarter-turn"]
        base = execute_program(state, root_id=resolved_ids[0])[0]
        base_points = np.asarray([(point.x, point.y) for point in base.points])
        center_array = np.asarray(center, dtype=np.float64)
        tolerance = float(proposal.metadata.get("geometry_tolerance", 0.015))
        errors = []
        for index, node_id in enumerate(resolved_ids[1:], start=1):
            expected = _rotate_points(base_points, center_array, index * step)
            actual_path = execute_program(state, root_id=node_id)[0]
            actual = np.asarray([(point.x, point.y) for point in actual_path.points])
            if len(actual) != len(expected):
                errors.append("rotated paths have different vertex counts")
                continue
            error = min(
                float(np.max(np.sqrt(np.sum((expected - actual) ** 2, axis=1)))),
                float(np.max(np.sqrt(np.sum((expected - actual[::-1]) ** 2, axis=1)))),
            )
            if error > tolerance:
                errors.append(f"target {node_id!r} is outside rotation tolerance")
        return errors

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        node_ids = [resolve_node_id(result, target) for target in proposal.target_ids]
        assert all(node_ids)
        resolved_ids = tuple(node_id for node_id in node_ids if node_id)
        instance_ids = [result.nodes[node_id].params["instance_id"] for node_id in resolved_ids]
        base_node_id = resolved_ids[0]
        base = result.instances[instance_ids[0]]
        support_ids = tuple(
            dict.fromkeys(
                support
                for instance_id in instance_ids
                for support in result.instances[instance_id].source_support_ids
            )
        )
        result.instances[base.id] = PrimitiveInstance(
            base.id,
            base.prototype_id,
            base.transform,
            support_ids,
            base.boundary_truncated,
            base.boundary_sides,
            base.visible_segment_range,
            base.boundary_touching,
        )
        center = [float(value) for value in proposal.metadata["center"]]
        step = int(proposal.metadata["step_quarter_turns"]) % 4
        replacement_id = unique_id(result.nodes, "node_rotate_repeat")
        replacement = ProgramNode(
            replacement_id,
            NodeType.ROTATE_REPEAT,
            (base_node_id,),
            {"count": len(resolved_ids), "center": center, "step_quarter_turns": step},
        )
        replace_sibling_set_with_node(result, resolved_ids, replacement)
        return self._finish(
            result,
            proposal,
            affected_ids=(base.id, replacement_id),
            details={
                "count": len(resolved_ids),
                "center": center,
                "step_quarter_turns": step,
                "collapsed_instance_ids": instance_ids[1:],
            },
        )


class RotateOperator(RotateRepeatOperator):
    rewrite_type = "rotate"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if len(proposal.target_ids) != 2:
            return ["rotate requires exactly two ordered targets"]
        return super().precondition_errors(state, proposal)
