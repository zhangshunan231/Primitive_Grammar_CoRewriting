"""Connect rewrite retaining independent child prototype identities."""

from __future__ import annotations

from dataclasses import replace
from math import hypot

from keyfret.program.executor import execute_program
from keyfret.program.types import NodeType, ProgramNode, ProgramState
from keyfret.rewrite.base import RewriteOperator, RewriteProposal
from keyfret.rewrite.utils import parent_map, replace_siblings_with_node, resolve_node_id, unique_id


def _closest_endpoints(left, right):
    choices = (
        ("start", "start", left.points[0], right.points[0]),
        ("start", "end", left.points[0], right.points[-1]),
        ("end", "start", left.points[-1], right.points[0]),
        ("end", "end", left.points[-1], right.points[-1]),
    )
    return min(
        choices,
        key=lambda item: hypot(item[2].x - item[3].x, item[2].y - item[3].y),
    )


class ConnectOperator(RewriteOperator):
    rewrite_type = "connect"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if len(proposal.target_ids) != 2:
            return ["connect requires two component targets"]
        node_ids = [resolve_node_id(state, target) for target in proposal.target_ids]
        if any(node_id is None for node_id in node_ids):
            return ["both targets must resolve to nodes"]
        left_id, right_id = node_ids
        assert left_id is not None and right_id is not None
        if left_id == right_id:
            return ["connect targets must be distinct"]
        parents = parent_map(state)
        if parents.get(left_id) is None or parents.get(left_id) != parents.get(right_id):
            return ["connect targets must be siblings"]
        parent = state.nodes[parents[left_id]]
        if parent.node_type not in (NodeType.COMPOSE, NodeType.GROUP):
            return ["connect targets must currently belong to Compose or Group"]
        left_paths = execute_program(state, root_id=left_id)
        right_paths = execute_program(state, root_id=right_id)
        if len(left_paths) != 1 or len(right_paths) != 1:
            return ["MVP Connect requires each target to render one path"]
        endpoint_a, endpoint_b, point_a, point_b = _closest_endpoints(left_paths[0], right_paths[0])
        distance = hypot(point_a.x - point_b.x, point_a.y - point_b.y)
        if distance > float(proposal.metadata.get("endpoint_tolerance", 0.015)):
            return ["closest terminal endpoints exceed tolerance"]
        if float(proposal.metadata.get("support_score", 1.0)) < float(
            proposal.metadata.get("minimum_support", 0.0)
        ):
            return ["connection region lacks foreground support"]
        return []

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        left_id = resolve_node_id(result, proposal.target_ids[0])
        right_id = resolve_node_id(result, proposal.target_ids[1])
        assert left_id is not None and right_id is not None
        left_path = execute_program(result, root_id=left_id)[0]
        right_path = execute_program(result, root_id=right_id)[0]
        endpoint_a, endpoint_b, point_a, point_b = _closest_endpoints(left_path, right_path)
        distance = hypot(point_a.x - point_b.x, point_a.y - point_b.y)

        if bool(proposal.metadata.get("snap", True)):
            right_node = result.nodes[right_id]
            if right_node.node_type is NodeType.INSTANCE:
                instance_id = right_node.params["instance_id"]
                instance = result.instances[instance_id]
                result.instances[instance_id] = replace(
                    instance,
                    transform=replace(
                        instance.transform,
                        tx=instance.transform.tx + point_a.x - point_b.x,
                        ty=instance.transform.ty + point_a.y - point_b.y,
                    ),
                )

        replacement_id = unique_id(result.nodes, "node_connect")
        replacement = ProgramNode(
            replacement_id,
            NodeType.CONNECT,
            (left_id, right_id),
            {
                "endpoint_a": endpoint_a,
                "endpoint_b": endpoint_b,
                "support_score": float(proposal.metadata.get("support_score", 1.0)),
            },
        )
        replace_siblings_with_node(result, left_id, right_id, replacement)
        return self._finish(
            result,
            proposal,
            affected_ids=(left_id, right_id),
            details={
                "endpoint_a": endpoint_a,
                "endpoint_b": endpoint_b,
                "distance_before_snap": distance,
            },
        )
