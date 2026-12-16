"""Rendering-preserving Split and compatible-path Merge rewrites."""

from __future__ import annotations

from dataclasses import replace
from math import hypot

from keyfret.program.executor import execute_program
from keyfret.program.types import (
    InstanceTransform,
    NodeType,
    PathPrototype,
    PrimitiveInstance,
    ProgramNode,
    ProgramState,
)
from keyfret.rewrite.base import RewriteOperator, RewriteProposal
from keyfret.rewrite.utils import (
    parent_map,
    remove_unreferenced_instances,
    replace_siblings_with_node,
    resolve_node_id,
    unique_id,
)


def _transform_vector(x: float, y: float, transform: InstanceTransform) -> tuple[float, float]:
    if transform.reflected:
        x = -x
    for _ in range(transform.quarter_turns % 4):
        x, y = -y, x
    return x, y


def _slice_groups(
    groups: dict[str, str], start: int, end: int
) -> dict[str, str]:
    result = {
        key: value
        for key, value in groups.items()
        if not key.startswith("lengths.")
    }
    for old_index in range(start, end):
        key = f"lengths.{old_index}"
        if key in groups:
            result[f"lengths.{old_index - start}"] = groups[key]
    return result


def _snapshot(prototype: PathPrototype) -> dict[str, object]:
    return {
        "directions": [direction.name for direction in prototype.directions],
        "lengths": list(prototype.lengths),
        "stroke_width": prototype.stroke_width,
        "double_line_spacing": prototype.double_line_spacing,
        "parameter_groups": dict(prototype.parameter_groups),
    }


class SplitOperator(RewriteOperator):
    rewrite_type = "split"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        errors: list[str] = []
        if len(proposal.target_ids) != 1:
            return ["split requires exactly one instance or instance-node target"]
        node_id = resolve_node_id(state, proposal.target_ids[0])
        if node_id is None or state.nodes[node_id].node_type is not NodeType.INSTANCE:
            return ["target must resolve to an instance leaf"]
        instance = state.instances[state.nodes[node_id].params["instance_id"]]
        prototype = state.prototypes[instance.prototype_id]
        index = proposal.metadata.get("split_index")
        if not isinstance(index, int) or not 0 < index < len(prototype.directions):
            errors.append("split_index must be an interior vertex index")
        return errors

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        node_id = resolve_node_id(result, proposal.target_ids[0])
        assert node_id is not None
        node = result.nodes[node_id]
        instance = result.instances[node.params["instance_id"]]
        prototype = result.prototypes[instance.prototype_id]
        index = int(proposal.metadata["split_index"])

        first_prototype_id = unique_id(result.prototypes, f"{prototype.id}_split_a")
        result.prototypes[first_prototype_id] = PathPrototype(
            first_prototype_id,
            prototype.directions[:index],
            prototype.lengths[:index],
            prototype.stroke_width,
            prototype.double_line_spacing,
            tuple(value for value in prototype.attachment_indices if value <= index),
            _slice_groups(prototype.parameter_groups, 0, index),
        )
        second_prototype_id = unique_id(result.prototypes, f"{prototype.id}_split_b")
        result.prototypes[second_prototype_id] = PathPrototype(
            second_prototype_id,
            prototype.directions[index:],
            prototype.lengths[index:],
            prototype.stroke_width,
            prototype.double_line_spacing,
            tuple(value - index for value in prototype.attachment_indices if value >= index),
            _slice_groups(prototype.parameter_groups, index, len(prototype.lengths)),
        )

        local_x = local_y = 0.0
        for direction, length in zip(prototype.directions[:index], prototype.lengths[:index]):
            dx, dy = direction.vector
            local_x += dx * length
            local_y += dy * length
        offset_x, offset_y = _transform_vector(local_x, local_y, instance.transform)

        first_instance_id = unique_id(result.instances, f"{instance.id}_split_a")
        second_instance_id = unique_id(result.instances, f"{instance.id}_split_b")
        support = instance.source_support_ids
        if len(support) == len(prototype.directions):
            first_support, second_support = support[:index], support[index:]
        else:
            first_support = second_support = support
        result.instances[first_instance_id] = PrimitiveInstance(
            first_instance_id,
            first_prototype_id,
            instance.transform,
            first_support,
            instance.boundary_truncated,
            instance.boundary_sides,
            instance.visible_segment_range,
            instance.boundary_touching,
        )
        result.instances[second_instance_id] = PrimitiveInstance(
            second_instance_id,
            second_prototype_id,
            replace(
                instance.transform,
                tx=instance.transform.tx + offset_x,
                ty=instance.transform.ty + offset_y,
            ),
            second_support,
            instance.boundary_truncated,
            instance.boundary_sides,
            instance.visible_segment_range,
            instance.boundary_touching,
        )
        first_node_id = unique_id(result.nodes, f"{node_id}_split_a")
        result.nodes[first_node_id] = ProgramNode(
            first_node_id, NodeType.INSTANCE, (), {"instance_id": first_instance_id}
        )
        second_node_id = unique_id(result.nodes, f"{node_id}_split_b")
        result.nodes[second_node_id] = ProgramNode(
            second_node_id, NodeType.INSTANCE, (), {"instance_id": second_instance_id}
        )
        connect = bool(proposal.metadata.get("connect", False))
        result.nodes[node_id] = ProgramNode(
            node_id,
            NodeType.CONNECT if connect else NodeType.COMPOSE,
            (first_node_id, second_node_id),
            ({"endpoint_a": "end", "endpoint_b": "start"} if connect else {}),
        )
        remove_unreferenced_instances(result)
        return self._finish(
            result,
            proposal,
            affected_ids=(node_id, first_instance_id, second_instance_id),
            details={
                "split_index": index,
                "original_prototype": _snapshot(prototype),
                "rendering_preserving": True,
            },
        )


class MergeOperator(RewriteOperator):
    rewrite_type = "merge"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if len(proposal.target_ids) != 2:
            return ["merge requires two ordered instance or instance-node targets"]
        node_ids = [resolve_node_id(state, target) for target in proposal.target_ids]
        if any(node_id is None for node_id in node_ids):
            return ["both targets must resolve to nodes"]
        left_id, right_id = node_ids
        assert left_id is not None and right_id is not None
        if state.nodes[left_id].node_type is not NodeType.INSTANCE or state.nodes[right_id].node_type is not NodeType.INSTANCE:
            return ["both targets must be instance leaves"]
        parents = parent_map(state)
        if parents.get(left_id) is None or parents.get(left_id) != parents.get(right_id):
            return ["merge targets must be siblings"]
        left_instance = state.instances[state.nodes[left_id].params["instance_id"]]
        right_instance = state.instances[state.nodes[right_id].params["instance_id"]]
        if (
            left_instance.transform.quarter_turns % 4 != right_instance.transform.quarter_turns % 4
            or left_instance.transform.reflected != right_instance.transform.reflected
        ):
            return ["instances must use the same discrete transform"]
        left_prototype = state.prototypes[left_instance.prototype_id]
        right_prototype = state.prototypes[right_instance.prototype_id]
        width_scale = max(left_prototype.stroke_width, right_prototype.stroke_width, 1e-8)
        tolerance = float(proposal.metadata.get("width_relative_tolerance", 0.25))
        errors: list[str] = []
        if abs(left_prototype.stroke_width - right_prototype.stroke_width) / width_scale > tolerance:
            errors.append("stroke widths are incompatible")
        left_path = execute_program(state, root_id=left_id)[0]
        right_path = execute_program(state, root_id=right_id)[0]
        distance = hypot(
            left_path.points[-1].x - right_path.points[0].x,
            left_path.points[-1].y - right_path.points[0].y,
        )
        if distance > float(proposal.metadata.get("endpoint_tolerance", 0.015)):
            errors.append("ordered endpoints are not close enough")
        if (right_prototype.directions[0].value - left_prototype.directions[-1].value) % 4 == 2:
            errors.append("merge would create an immediate U-turn")
        return errors

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        left_node_id = resolve_node_id(result, proposal.target_ids[0])
        right_node_id = resolve_node_id(result, proposal.target_ids[1])
        assert left_node_id is not None and right_node_id is not None
        left_instance = result.instances[result.nodes[left_node_id].params["instance_id"]]
        right_instance = result.instances[result.nodes[right_node_id].params["instance_id"]]
        left = result.prototypes[left_instance.prototype_id]
        right = result.prototypes[right_instance.prototype_id]

        directions = list(left.directions)
        lengths = list(left.lengths)
        groups = dict(left.parameter_groups)
        offset = len(lengths)
        if directions[-1] is right.directions[0]:
            lengths[-1] += right.lengths[0]
            right_start = 1
        else:
            right_start = 0
        for index in range(right_start, len(right.directions)):
            directions.append(right.directions[index])
            lengths.append(right.lengths[index])
            group = right.parameter_groups.get(f"lengths.{index}")
            if group:
                groups[f"lengths.{len(lengths) - 1}"] = group
        for field_name in ("stroke_width", "double_line_spacing"):
            if field_name not in groups and field_name in right.parameter_groups:
                groups[field_name] = right.parameter_groups[field_name]

        prototype_id = unique_id(result.prototypes, "proto_merged")
        widths = (left.stroke_width, right.stroke_width)
        spacings = [value for value in (left.double_line_spacing, right.double_line_spacing) if value is not None]
        result.prototypes[prototype_id] = PathPrototype(
            prototype_id,
            tuple(directions),
            tuple(lengths),
            sum(widths) / 2.0,
            (sum(spacings) / len(spacings) if spacings else None),
            (),
            groups,
        )
        instance_id = unique_id(result.instances, "inst_merged")
        result.instances[instance_id] = PrimitiveInstance(
            instance_id,
            prototype_id,
            left_instance.transform,
            left_instance.source_support_ids + right_instance.source_support_ids,
            left_instance.boundary_truncated or right_instance.boundary_truncated,
            tuple(dict.fromkeys(left_instance.boundary_sides + right_instance.boundary_sides)),
            None,
            left_instance.boundary_touching or right_instance.boundary_touching,
        )
        replacement_id = unique_id(result.nodes, "node_merged")
        replacement = ProgramNode(
            replacement_id, NodeType.INSTANCE, (), {"instance_id": instance_id}
        )
        replace_siblings_with_node(result, left_node_id, right_node_id, replacement)
        return self._finish(
            result,
            proposal,
            affected_ids=(instance_id, prototype_id),
            details={"merged_nodes": [left_node_id, right_node_id]},
        )
