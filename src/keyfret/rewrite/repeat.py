"""Translation Repeat rewrite and safe repeat-count editing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from math import hypot

from keyfret.program.canonicalize import canonicalize_program, structural_signature
from keyfret.program.types import (
    AxisDirection,
    NodeType,
    PathPrototype,
    PrimitiveInstance,
    ProgramNode,
    ProgramState,
)
from keyfret.program.validation import validate_program
from keyfret.rewrite.base import RewriteOperator, RewriteProposal
from keyfret.rewrite.proposals import prototypes_geometrically_compatible
from keyfret.rewrite.utils import (
    parent_map,
    remove_unreachable_nodes,
    replace_sibling_set_with_node,
    resolve_node_id,
    unique_id,
)


class RepeatOperator(RewriteOperator):
    rewrite_type = "repeat"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if len(proposal.target_ids) < 2:
            return ["repeat requires at least two ordered instance targets"]
        node_ids = [resolve_node_id(state, target) for target in proposal.target_ids]
        if any(node_id is None for node_id in node_ids) or len(set(node_ids)) != len(node_ids):
            return ["all repeat targets must resolve to distinct nodes"]
        resolved_ids = [node_id for node_id in node_ids if node_id]
        if any(state.nodes[node_id].node_type is not NodeType.INSTANCE for node_id in resolved_ids):
            return ["repeat targets must be instance leaves"]
        parents = parent_map(state)
        if len({parents.get(node_id) for node_id in resolved_ids}) != 1 or parents.get(resolved_ids[0]) is None:
            return ["repeat targets must be siblings"]
        instances = [state.instances[state.nodes[node_id].params["instance_id"]] for node_id in resolved_ids]
        if not prototypes_geometrically_compatible(
            [state.prototypes[instance.prototype_id] for instance in instances]
        ):
            return ["repeat targets must be geometrically compatible prototypes"]
        if len({(instance.transform.quarter_turns % 4, instance.transform.reflected) for instance in instances}) != 1:
            return ["repeat targets must share one discrete transform"]
        displacement = proposal.metadata.get("displacement")
        if not (
            isinstance(displacement, (list, tuple))
            and len(displacement) == 2
            and all(isinstance(value, (int, float)) for value in displacement)
        ):
            return ["repeat displacement must be a numeric pair"]
        dx, dy = float(displacement[0]), float(displacement[1])
        if hypot(dx, dy) <= 1e-9:
            return ["repeat displacement cannot be zero"]
        origin = proposal.metadata.get("origin")
        if origin is None:
            first = instances[0].transform
            origin = [first.tx + first.residual_dx, first.ty + first.residual_dy]
        tolerance = float(proposal.metadata.get("position_tolerance", 0.015))
        cross_axis_tolerance = float(
            proposal.metadata.get("cross_axis_tolerance", tolerance)
        )
        dominant_axis = 0 if abs(dx) >= abs(dy) else 1
        errors = []
        for index, instance in enumerate(instances):
            actual = (
                instance.transform.tx + instance.transform.residual_dx,
                instance.transform.ty + instance.transform.residual_dy,
            )
            expected = (float(origin[0]) + index * dx, float(origin[1]) + index * dy)
            residual = (
                abs(actual[0] - expected[0]),
                abs(actual[1] - expected[1]),
            )
            if (
                residual[dominant_axis] > tolerance
                or residual[1 - dominant_axis] > cross_axis_tolerance
            ):
                errors.append(f"instance {instance.id!r} is outside the arithmetic run tolerance")
        return errors

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        node_ids = [resolve_node_id(result, target) for target in proposal.target_ids]
        assert all(node_ids)
        resolved_ids = tuple(node_id for node_id in node_ids if node_id)
        instance_ids = [result.nodes[node_id].params["instance_id"] for node_id in resolved_ids]
        instances = [result.instances[instance_id] for instance_id in instance_ids]
        base_node_id = resolved_ids[0]
        base = instances[0]
        dx, dy = (float(value) for value in proposal.metadata["displacement"])
        closure_sign: int | None = None
        previous = state.rewrite_record or {}
        snapshots = (
            previous.get("original_prototypes", {})
            if previous.get("rewrite_type") == "tie"
            else {}
        )
        tied = result.prototypes[base.prototype_id]
        compatible_snapshots = []
        for instance_id in instance_ids:
            snapshot = snapshots.get(instance_id)
            if not isinstance(snapshot, dict):
                continue
            directions = tuple(
                AxisDirection[name] for name in snapshot.get("directions", ())
            )
            lengths = tuple(float(value) for value in snapshot.get("lengths", ()))
            if directions != tied.directions or len(lengths) != len(tied.lengths):
                continue
            local_x = sum(
                direction.vector[0] * length
                for direction, length in zip(directions, lengths)
            )
            local_y = sum(
                direction.vector[1] * length
                for direction, length in zip(directions, lengths)
            )
            if base.transform.reflected:
                local_x = -local_x
            for _ in range(base.transform.quarter_turns % 4):
                local_x, local_y = -local_y, local_x
            closure_error = min(
                hypot(local_x - dx, local_y - dy),
                hypot(local_x + dx, local_y + dy),
            )
            compatible_snapshots.append(
                (closure_error, instance_id, snapshot, lengths)
            )
        if compatible_snapshots:
            closure_error, _, snapshot, selected_lengths = min(
                compatible_snapshots,
                key=lambda item: (item[0], item[1]),
            )
            tolerance = float(proposal.metadata.get("position_tolerance", 0.015))
            if closure_error <= 2.0 * tolerance:
                # Independent per-segment medians can break the endpoint
                # closure that makes adjacent Repeat instances meet.  Use the
                # closest observed member, then minimally project one segment
                # on each axis so its endpoint vector equals the fitted step.
                lengths = list(selected_lengths)
                world_directions = []
                for direction in tied.directions:
                    world_x, world_y = direction.vector
                    if base.transform.reflected:
                        world_x = -world_x
                    for _ in range(base.transform.quarter_turns % 4):
                        world_x, world_y = -world_y, world_x
                    world_directions.append((world_x, world_y))
                endpoint_x = sum(
                    vector[0] * length
                    for vector, length in zip(world_directions, lengths)
                )
                endpoint_y = sum(
                    vector[1] * length
                    for vector, length in zip(world_directions, lengths)
                )
                desired = min(
                    ((dx, dy), (-dx, -dy)),
                    key=lambda value: hypot(
                        endpoint_x - value[0],
                        endpoint_y - value[1],
                    ),
                )
                closure_sign = 1 if desired == (dx, dy) else -1
                for axis, residual in enumerate(
                    (desired[0] - endpoint_x, desired[1] - endpoint_y)
                ):
                    if abs(residual) <= 1e-12:
                        continue
                    aligned = [
                        index
                        for index, vector in enumerate(world_directions)
                        if abs(vector[axis]) > 0.5
                    ]
                    for index in sorted(
                        aligned,
                        key=lambda item: lengths[item],
                        reverse=True,
                    ):
                        adjusted = (
                            lengths[index]
                            + residual / world_directions[index][axis]
                        )
                        if adjusted > 1e-8:
                            lengths[index] = adjusted
                            break
                result.prototypes[tied.id] = PathPrototype(
                    tied.id,
                    tied.directions,
                    tuple(lengths),
                    float(snapshot["stroke_width"]),
                    (
                        float(snapshot["double_line_spacing"])
                        if snapshot.get("double_line_spacing") is not None
                        else None
                    ),
                    tied.attachment_indices,
                    tied.parameter_groups,
                )
        origin = proposal.metadata.get("origin")
        if origin is None:
            origin = [base.transform.tx + base.transform.residual_dx, base.transform.ty + base.transform.residual_dy]
        support_ids = tuple(dict.fromkeys(item for instance in instances for item in instance.source_support_ids))
        result.instances[base.id] = PrimitiveInstance(
            base.id,
            base.prototype_id,
            replace(
                base.transform,
                tx=float(origin[0]),
                ty=float(origin[1]),
                residual_dx=0.0,
                residual_dy=0.0,
            ),
            support_ids,
            base.boundary_truncated,
            base.boundary_sides,
            base.visible_segment_range,
            base.boundary_touching,
        )
        replacement_id = unique_id(result.nodes, "node_repeat")
        replacement_params = {
            "count": len(resolved_ids),
            "origin": list(origin),
            "displacement": [dx, dy],
        }
        if closure_sign is not None:
            replacement_params["shared_endpoint_closure"] = True
            replacement_params["closure_sign"] = closure_sign
        replacement = ProgramNode(
            replacement_id,
            NodeType.REPEAT,
            (base_node_id,),
            replacement_params,
        )
        replace_sibling_set_with_node(result, resolved_ids, replacement)
        return self._finish(
            result,
            proposal,
            affected_ids=(base.id, replacement_id),
            details={
                "count": len(resolved_ids),
                "origin": list(origin),
                "displacement": [dx, dy],
                "collapsed_instance_ids": instance_ids[1:],
            },
        )


class GridRepeatOperator(RewriteOperator):
    """Collapse a complete axis-aligned instance lattice into nested Repeats."""

    rewrite_type = "grid_repeat"

    def precondition_errors(
        self,
        state: ProgramState,
        proposal: RewriteProposal,
    ) -> list[str]:
        rows = int(proposal.metadata.get("row_count", 0))
        columns = int(proposal.metadata.get("column_count", 0))
        if rows < 2 or columns < 2 or rows * columns != len(proposal.target_ids):
            return ["grid_repeat requires a complete grid with at least 2x2 instances"]
        node_ids = [resolve_node_id(state, target) for target in proposal.target_ids]
        if any(node_id is None for node_id in node_ids):
            return ["all grid_repeat targets must resolve to nodes"]
        resolved_ids = [node_id for node_id in node_ids if node_id]
        if len(set(resolved_ids)) != len(resolved_ids):
            return ["grid_repeat targets must be distinct"]
        if any(
            state.nodes[node_id].node_type is not NodeType.INSTANCE
            for node_id in resolved_ids
        ):
            return ["grid_repeat targets must be instance leaves"]
        parents = parent_map(state)
        if len({parents.get(node_id) for node_id in resolved_ids}) != 1:
            return ["grid_repeat targets must be siblings"]
        instances = [
            state.instances[state.nodes[node_id].params["instance_id"]]
            for node_id in resolved_ids
        ]
        if not prototypes_geometrically_compatible(
            [state.prototypes[instance.prototype_id] for instance in instances]
        ):
            return ["grid_repeat targets must be geometrically compatible prototypes"]
        if len(
            {
                (
                    instance.transform.quarter_turns % 4,
                    instance.transform.reflected,
                )
                for instance in instances
            }
        ) != 1:
            return ["grid_repeat targets must share one discrete transform"]
        column_step = proposal.metadata.get("column_displacement")
        row_step = proposal.metadata.get("row_displacement")
        if not (
            isinstance(column_step, (list, tuple))
            and isinstance(row_step, (list, tuple))
            and len(column_step) == len(row_step) == 2
        ):
            return ["grid_repeat displacements must be numeric pairs"]
        try:
            column_dx, column_dy = (float(value) for value in column_step)
            row_dx, row_dy = (float(value) for value in row_step)
        except (TypeError, ValueError):
            return ["grid_repeat displacements must be numeric pairs"]
        if hypot(column_dx, column_dy) <= 1e-9 or hypot(row_dx, row_dy) <= 1e-9:
            return ["grid_repeat displacements cannot be zero"]
        cosine = abs(column_dx * row_dx + column_dy * row_dy) / (
            hypot(column_dx, column_dy) * hypot(row_dx, row_dy)
        )
        if cosine > 0.1:
            return ["grid_repeat displacement axes must be orthogonal"]
        origin = proposal.metadata.get("origin")
        if not (
            isinstance(origin, (list, tuple))
            and len(origin) == 2
        ):
            return ["grid_repeat origin must be a numeric pair"]
        tolerance = float(proposal.metadata.get("position_tolerance", 0.015))
        errors = []
        for index, instance in enumerate(instances):
            row, column = divmod(index, columns)
            expected = (
                float(origin[0]) + column * column_dx + row * row_dx,
                float(origin[1]) + column * column_dy + row * row_dy,
            )
            actual = (
                instance.transform.tx + instance.transform.residual_dx,
                instance.transform.ty + instance.transform.residual_dy,
            )
            if hypot(actual[0] - expected[0], actual[1] - expected[1]) > tolerance:
                errors.append(
                    f"instance {instance.id!r} is outside the fitted grid tolerance"
                )
        return errors

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        node_ids = [resolve_node_id(result, target) for target in proposal.target_ids]
        assert all(node_ids)
        resolved_ids = tuple(node_id for node_id in node_ids if node_id)
        instance_ids = [
            result.nodes[node_id].params["instance_id"] for node_id in resolved_ids
        ]
        instances = [result.instances[instance_id] for instance_id in instance_ids]
        rows = int(proposal.metadata["row_count"])
        columns = int(proposal.metadata["column_count"])
        origin = [float(value) for value in proposal.metadata["origin"]]
        column_step = [
            float(value) for value in proposal.metadata["column_displacement"]
        ]
        row_step = [
            float(value) for value in proposal.metadata["row_displacement"]
        ]
        base_node_id = resolved_ids[0]
        base = instances[0]
        support_ids = tuple(
            dict.fromkeys(
                support_id
                for instance in instances
                for support_id in instance.source_support_ids
            )
        )
        result.instances[base.id] = PrimitiveInstance(
            base.id,
            base.prototype_id,
            replace(
                base.transform,
                tx=origin[0],
                ty=origin[1],
                residual_dx=0.0,
                residual_dy=0.0,
            ),
            support_ids,
            base.boundary_truncated,
            base.boundary_sides,
            base.visible_segment_range,
            base.boundary_touching,
        )
        parents = parent_map(result)
        parent_id = parents[resolved_ids[0]]
        parent = result.nodes[parent_id]
        inner_id = unique_id(result.nodes, "node_grid_inner")
        inner = ProgramNode(
            inner_id,
            NodeType.REPEAT,
            (base_node_id,),
            {
                "count": columns,
                "origin": origin,
                "displacement": column_step,
            },
        )
        outer_id = unique_id(result.nodes, "node_grid_outer")
        outer = ProgramNode(
            outer_id,
            NodeType.REPEAT,
            (inner_id,),
            {
                "count": rows,
                "origin": origin,
                "displacement": row_step,
            },
        )
        targets = set(resolved_ids)
        result.nodes[inner_id] = inner
        if len(parent.children) == len(targets) and set(parent.children) == targets:
            result.nodes[parent_id] = ProgramNode(
                parent_id,
                outer.node_type,
                outer.children,
                dict(outer.params),
            )
            affected_outer_id = parent_id
        else:
            children = list(parent.children)
            first = min(children.index(node_id) for node_id in resolved_ids)
            children = [node_id for node_id in children if node_id not in targets]
            children.insert(first, outer_id)
            result.nodes[outer_id] = outer
            result.nodes[parent_id] = ProgramNode(
                parent.id,
                parent.node_type,
                tuple(children),
                dict(parent.params),
            )
            affected_outer_id = outer_id
        for node_id in resolved_ids[1:]:
            result.nodes.pop(node_id, None)
        remove_unreachable_nodes(result)
        return self._finish(
            result,
            proposal,
            affected_ids=(base.id, inner_id, affected_outer_id),
            details={
                "row_count": rows,
                "column_count": columns,
                "origin": origin,
                "column_displacement": column_step,
                "row_displacement": row_step,
                "collapsed_instance_ids": instance_ids[1:],
            },
        )


def edit_repeat_count(state: ProgramState, node_id: str, count: int) -> ProgramState:
    """Return a new valid program with an edited integer repeat count."""

    if node_id not in state.nodes or state.nodes[node_id].node_type is not NodeType.REPEAT:
        raise ValueError(f"node {node_id!r} is not a Repeat")
    if not isinstance(count, int) or count < 2:
        raise ValueError("repeat count must be an integer >= 2")
    result = deepcopy(state)
    node = result.nodes[node_id]
    previous = int(node.params["count"])
    params = dict(node.params)
    params["count"] = count
    result.nodes[node_id] = ProgramNode(node.id, node.node_type, node.children, params)
    result.primitive_graph_version += 1
    result.search_depth += 1
    result.parent_state_id = state.structural_signature or structural_signature(state)
    result.rewrite_record = {
        "proposal_id": f"edit_repeat_count:{node_id}",
        "rewrite_type": "edit_repeat_count",
        "target_ids": [node_id],
        "count_before": previous,
        "count_after": count,
        "relation_update": "local_invalidated",
    }
    result.energy = None
    result.loss_terms = {}
    result.structural_signature = None
    validate_program(result, raise_on_error=True)
    return canonicalize_program(result)
