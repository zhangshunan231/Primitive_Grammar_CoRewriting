"""Compete for explicit terminal instances during joint program search."""

from __future__ import annotations

from dataclasses import replace
from math import exp, isfinite

import numpy as np
from scipy.spatial import cKDTree

from keyfret.program.executor import RenderedPath, execute_program
from keyfret.program.types import NodeType, ProgramNode, ProgramState
from keyfret.rewrite.base import RewriteOperator, RewriteProposal
from keyfret.rewrite.utils import parent_map, replace_sibling_set_with_node, unique_id


def _sample_path(path: RenderedPath) -> np.ndarray:
    points = np.asarray([(point.x, point.y) for point in path.points])
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    return np.concatenate(
        [
            start + np.linspace(0.0, 1.0, max(2, int(np.ceil(length / 0.006))), endpoint=False)[:, None] * segment
            for start, segment, length in zip(points[:-1], segments, lengths, strict=True)
        ] + [points[-1:]]
    )


def _terminal_error(
    template: RenderedPath,
    candidate: RenderedPath,
    displacement: np.ndarray,
    tolerance: float,
) -> float | None:
    if abs(template.stroke_width - candidate.stroke_width) > 0.35 * max(
        template.stroke_width, candidate.stroke_width
    ):
        return None
    if template.double_line_spacing != candidate.double_line_spacing:
        return None
    expected = _sample_path(template) + displacement
    observed = _sample_path(candidate)
    # Screen unrelated shapes before comparing sampled centerlines.
    bounds_a = np.stack((expected.min(axis=0), expected.max(axis=0)))
    bounds_b = np.stack((observed.min(axis=0), observed.max(axis=0)))
    if np.max(abs(bounds_a - bounds_b)) > 2 * tolerance:
        return None
    forward = cKDTree(observed).query(expected)[0]
    backward = cKDTree(expected).query(observed)[0]
    if min(np.mean(forward <= tolerance), np.mean(backward <= tolerance)) < 0.85:
        return None
    return float((forward.mean() + backward.mean()) / 2)


def generate_repeat_extension_proposals(
    state: ProgramState, *, position_tolerance: float,
) -> list[RewriteProposal]:
    """Propose absorbing geometrically supported siblings at either end of a Repeat."""
    proposals = []
    for parent in state.nodes.values():
        if parent.node_type not in (NodeType.COMPOSE, NodeType.GROUP):
            continue
        leaves = [node for child in parent.children if (node := state.nodes[child]).node_type is NodeType.INSTANCE]
        repeats = [node for child in parent.children if (node := state.nodes[child]).node_type is NodeType.REPEAT]
        if not leaves or not repeats:
            continue
        leaf_paths = {node.id: execute_program(state, root_id=node.id)[0] for node in leaves}
        for repeat in repeats:
            child = state.nodes[repeat.children[0]]
            if child.node_type is not NodeType.INSTANCE:
                continue
            base = state.instances[str(child.params["instance_id"])]
            if base.boundary_truncated or base.visible_segment_range is not None:
                continue
            template, = execute_program(state, root_id=child.id)
            displacement = np.asarray(repeat.params["displacement"])
            ends = {}
            for index in (-1, int(repeat.params["count"])):
                candidates = [
                    (error, leaf_id)
                    for leaf_id, path in leaf_paths.items()
                    if (error := _terminal_error(template, path, index * displacement, position_tolerance)) is not None
                ]
                if candidates:
                    ends[index] = min(candidates)
            configurations = [(index,) for index in ends]
            if len(ends) == 2 and len({leaf for _, leaf in ends.values()}) == 2:
                configurations.append(tuple(ends))
            for indices in configurations:
                targets = tuple(ends[index][1] for index in indices)
                error = max(ends[index][0] for index in indices)
                proposals.append(
                    RewriteProposal(
                        f"extend_repeat:{repeat.id}:{':'.join(targets)}", "extend_repeat", (repeat.id, *targets),
                        cheap_score=exp(-error / position_tolerance),
                        metadata={
                            "terminal_indices": list(indices), "position_tolerance": position_tolerance,
                            "fit_error": error, "expected_parameter_reduction": 4 * len(targets),
                        },
                    )
                )
    return proposals


class ExtendRepeatOperator(RewriteOperator):
    rewrite_type = "extend_repeat"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if not 2 <= len(proposal.target_ids) <= 3 or len(set(proposal.target_ids)) != len(proposal.target_ids):
            return ["expected a repeat and one or two distinct terminal instances"]
        if any(node_id not in state.nodes for node_id in proposal.target_ids):
            return ["all extension targets must resolve to nodes"]
        repeat, *leaves = [state.nodes[node_id] for node_id in proposal.target_ids]
        if repeat.node_type is not NodeType.REPEAT or any(node.node_type is not NodeType.INSTANCE for node in leaves):
            return ["expected a repeat followed by instance leaves"]
        child = state.nodes[repeat.children[0]]
        if child.node_type is not NodeType.INSTANCE:
            return ["terminal extension requires a one-stroke operand"]
        parents = parent_map(state)
        parent_id = parents.get(repeat.id)
        if (
            parent_id is None or state.nodes[parent_id].node_type not in (NodeType.COMPOSE, NodeType.GROUP)
            or any(parents.get(node.id) != parent_id for node in leaves)
        ):
            return ["extension targets must be siblings in a composition"]
        terminal_indices = proposal.metadata.get("terminal_indices", [])
        if (
            len(terminal_indices) != len(leaves) or len(set(terminal_indices)) != len(leaves)
            or any(index not in (-1, int(repeat.params["count"])) for index in terminal_indices)
        ):
            return ["each target must occupy a distinct adjacent terminal slot"]
        tolerance = float(proposal.metadata.get("position_tolerance", 0.015))
        if not isfinite(tolerance) or tolerance <= 0.0:
            return ["terminal tolerance must be positive"]
        base = state.instances[str(child.params["instance_id"])]
        if base.boundary_truncated or base.visible_segment_range is not None:
            return ["the repeated operand must be a complete stroke"]
        template, = execute_program(state, root_id=child.id)
        step = np.asarray(repeat.params["displacement"])
        for index, leaf in zip(terminal_indices, leaves, strict=True):
            path, = execute_program(state, root_id=leaf.id)
            if _terminal_error(template, path, index * step, tolerance) is None:
                return ["a terminal stroke does not agree with the repeated operand"]
        return []

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        repeat, *leaves = [result.nodes[node_id] for node_id in proposal.target_ids]
        child = result.nodes[repeat.children[0]]
        base = result.instances[str(child.params["instance_id"])]
        dx, dy = repeat.params["displacement"]
        prepend = -1 in proposal.metadata["terminal_indices"]
        transform = base.transform
        if prepend:
            transform = replace(transform, tx=transform.tx - dx, ty=transform.ty - dy)
        support_ids = tuple(dict.fromkeys((
            *base.source_support_ids,
            *(support for node in leaves for support in result.instances[str(node.params["instance_id"])].source_support_ids),
        )))
        instance_id = unique_id(result.instances, "inst_extended_repeat")
        result.instances[instance_id] = replace(
            base, id=instance_id, transform=transform, source_support_ids=support_ids,
        )
        result.nodes[child.id] = replace(child, params={"instance_id": instance_id})
        count = int(repeat.params["count"]) + len(leaves)
        replacement = ProgramNode(
            unique_id(result.nodes, "node_repeat_extended"), NodeType.REPEAT, (child.id,),
            {
                **repeat.params, "count": count,
                "origin": [transform.tx + transform.residual_dx, transform.ty + transform.residual_dy],
            },
        )
        replace_sibling_set_with_node(result, proposal.target_ids, replacement)
        return self._finish(result, proposal, affected_ids=(instance_id,), details={"count": count})
