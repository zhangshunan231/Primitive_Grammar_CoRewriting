"""Deterministic M3 proposal generation from current program geometry."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import exp, hypot

from keyfret.program.executor import execute_program
from keyfret.program.types import NodeType, PathPrototype, ProgramState
from keyfret.rewrite.base import RewriteProposal
from keyfret.rewrite.utils import parent_map


PROTOTYPE_RELATIVE_TOLERANCE = 0.35


def prototypes_geometrically_compatible(
    prototypes: list[PathPrototype],
    *,
    relative_tolerance: float = PROTOTYPE_RELATIVE_TOLERANCE,
) -> bool:
    """Whether instances can share one operator without sharing a prototype.

    Geometry compatibility (directions, per-segment lengths, stroke width)
    is what a procedural operator needs; prototype identity is only one way
    to establish it.  Decoupling the two lets operators apply to untied
    instances, so disabling prototype sharing does not make grammar recovery
    unreachable.
    """

    if not prototypes:
        return True
    base = prototypes[0]
    for prototype in prototypes[1:]:
        if prototype.directions != base.directions:
            return False
        if len(prototype.lengths) != len(base.lengths):
            return False
        if (
            abs(prototype.stroke_width - base.stroke_width)
            > relative_tolerance
            * max(prototype.stroke_width, base.stroke_width, 1e-8)
        ):
            return False
        if any(
            abs(left - right)
            > relative_tolerance * max(abs(left), abs(right), 1e-8)
            for left, right in zip(prototype.lengths, base.lengths)
        ):
            return False
    return True


def generate_split_proposals(state: ProgramState) -> list[RewriteProposal]:
    proposals: list[RewriteProposal] = []
    for node_id, node in state.nodes.items():
        if node.node_type is not NodeType.INSTANCE:
            continue
        instance = state.instances[node.params["instance_id"]]
        prototype = state.prototypes[instance.prototype_id]
        for index in range(1, len(prototype.directions)):
            balance = min(index, len(prototype.directions) - index) / len(prototype.directions)
            proposals.append(
                RewriteProposal(
                    f"split:{node_id}:{index}",
                    "split",
                    (node_id,),
                    cheap_score=balance,
                    metadata={"split_index": index, "connect": True},
                )
            )
    return proposals


def _sibling_instance_pairs(state: ProgramState):
    for parent_id, parent in state.nodes.items():
        if parent.node_type not in (NodeType.COMPOSE, NodeType.GROUP, NodeType.CONNECT):
            continue
        leaves = [
            child
            for child in parent.children
            if state.nodes[child].node_type is NodeType.INSTANCE
        ]
        for left, right in combinations(leaves, 2):
            yield parent_id, left, right


def generate_merge_proposals(
    state: ProgramState, *, endpoint_tolerance: float = 0.015
) -> list[RewriteProposal]:
    proposals: list[RewriteProposal] = []
    for _, left_id, right_id in _sibling_instance_pairs(state):
        for first, second in ((left_id, right_id), (right_id, left_id)):
            left = execute_program(state, root_id=first)[0]
            right = execute_program(state, root_id=second)[0]
            distance = hypot(
                left.points[-1].x - right.points[0].x,
                left.points[-1].y - right.points[0].y,
            )
            if distance <= endpoint_tolerance * 2.0:
                proposals.append(
                    RewriteProposal(
                        f"merge:{first}:{second}",
                        "merge",
                        (first, second),
                        cheap_score=exp(-distance / max(endpoint_tolerance, 1e-8)),
                        metadata={"endpoint_tolerance": endpoint_tolerance},
                    )
                )
    return proposals


def generate_tie_proposals(state: ProgramState) -> list[RewriteProposal]:
    groups: dict[tuple, list[str]] = defaultdict(list)
    for instance_id, instance in state.instances.items():
        prototype = state.prototypes[instance.prototype_id]
        groups[(prototype.directions, len(prototype.lengths), prototype.double_line_spacing is None)].append(instance_id)
    proposals = []
    for index, instance_ids in enumerate(groups.values()):
        if len(instance_ids) < 2:
            continue
        subsets = [tuple(instance_ids)]
        if len(instance_ids) >= 4:
            positions = [
                (
                    state.instances[instance_id].transform.tx
                    + state.instances[instance_id].transform.residual_dx,
                    state.instances[instance_id].transform.ty
                    + state.instances[instance_id].transform.residual_dy,
                )
                for instance_id in instance_ids
            ]
            spread_x = max(value[0] for value in positions) - min(
                value[0] for value in positions
            )
            spread_y = max(value[1] for value in positions) - min(
                value[1] for value in positions
            )
            axis = 0 if spread_x >= spread_y else 1
            ordered_indices = sorted(
                range(len(instance_ids)),
                key=lambda item: (
                    positions[item][axis],
                    positions[item][1 - axis],
                    instance_ids[item],
                ),
            )
            subsets.extend(
                tuple(
                    instance_id
                    for item_index, instance_id in enumerate(instance_ids)
                    if item_index != omitted
                )
                for omitted in (ordered_indices[0], ordered_indices[-1])
            )
        for subset_index, subset in enumerate(subsets):
            prototypes = [
                state.prototypes[state.instances[item].prototype_id]
                for item in subset
            ]
            means = [
                sum(prototype.lengths) / len(prototype.lengths)
                for prototype in prototypes
            ]
            scale = max(sum(means) / len(means), 1e-8)
            spread = max(means) - min(means)
            proposals.append(
                RewriteProposal(
                    f"tie:{index:04d}:{subset_index:04d}",
                    "tie",
                    subset,
                    cheap_score=exp(
                        -spread / (PROTOTYPE_RELATIVE_TOLERANCE * scale)
                    ),
                    metadata={
                        "mode": "full",
                        "robust_subset": len(subset) != len(instance_ids),
                    },
                )
            )
    return proposals


def generate_untie_proposals(state: ProgramState) -> list[RewriteProposal]:
    references: dict[str, list[str]] = defaultdict(list)
    for instance_id, instance in state.instances.items():
        references[instance.prototype_id].append(instance_id)
    return [
        RewriteProposal(
            f"untie:{instance_id}", "untie", (instance_id,), cheap_score=0.0
        )
        for instance_ids in references.values()
        if len(instance_ids) > 1
        for instance_id in instance_ids
    ]


def generate_reassignment_proposals(state: ProgramState) -> list[RewriteProposal]:
    proposals = []
    for instance_id, instance in state.instances.items():
        current = state.prototypes[instance.prototype_id]
        for prototype_id, prototype in state.prototypes.items():
            if prototype_id == instance.prototype_id or prototype.directions != current.directions:
                continue
            scale = max(sum(current.lengths), sum(prototype.lengths), 1e-8)
            difference = sum(abs(a - b) for a, b in zip(current.lengths, prototype.lengths))
            proposals.append(
                RewriteProposal(
                    f"reassign:{instance_id}:{prototype_id}",
                    "reassignment",
                    (instance_id,),
                    cheap_score=exp(
                        -difference / (PROTOTYPE_RELATIVE_TOLERANCE * scale)
                    ),
                    metadata={"prototype_id": prototype_id},
                )
            )
    return proposals


def generate_connect_proposals(
    state: ProgramState, *, endpoint_tolerance: float = 0.015
) -> list[RewriteProposal]:
    proposals = []
    for parent_id, left_id, right_id in _sibling_instance_pairs(state):
        if state.nodes[parent_id].node_type is NodeType.CONNECT:
            continue
        left = execute_program(state, root_id=left_id)[0]
        right = execute_program(state, root_id=right_id)[0]
        distance = min(
            hypot(a.x - b.x, a.y - b.y)
            for a in (left.points[0], left.points[-1])
            for b in (right.points[0], right.points[-1])
        )
        if distance <= endpoint_tolerance * 2.0:
            support_score = exp(
                -distance / max(endpoint_tolerance, 1e-8)
            )
            proposals.append(
                RewriteProposal(
                    f"connect:{left_id}:{right_id}",
                    "connect",
                    (left_id, right_id),
                    cheap_score=support_score,
                    metadata={
                        "endpoint_tolerance": endpoint_tolerance,
                        "support_score": support_score,
                    },
                )
            )
    return proposals


def generate_m3_proposals(state: ProgramState) -> list[RewriteProposal]:
    proposals = (
        generate_split_proposals(state)
        + generate_merge_proposals(state)
        + generate_tie_proposals(state)
        + generate_untie_proposals(state)
        + generate_reassignment_proposals(state)
        + generate_connect_proposals(state)
    )
    return sorted(proposals, key=lambda proposal: (-proposal.cheap_score, proposal.proposal_id))
