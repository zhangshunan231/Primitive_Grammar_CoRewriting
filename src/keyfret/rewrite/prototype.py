"""Prototype Tie, Untie, and Reassignment rewrites."""

from __future__ import annotations

from dataclasses import replace
from statistics import median
from typing import Any

from keyfret.program.types import (
    AxisDirection,
    InstanceTransform,
    NodeType,
    PathPrototype,
    ProgramState,
)
from keyfret.rewrite.base import RewriteOperator, RewriteProposal
from keyfret.rewrite.utils import resolve_node_id, unique_id


def _resolve_instance_id(state: ProgramState, target_id: str) -> str | None:
    if target_id in state.instances:
        return target_id
    node_id = resolve_node_id(state, target_id)
    if node_id is None:
        return None
    node = state.nodes[node_id]
    return str(node.params["instance_id"]) if node.node_type is NodeType.INSTANCE else None


def _prototype_snapshot(prototype: PathPrototype) -> dict[str, Any]:
    return {
        "directions": [direction.name for direction in prototype.directions],
        "lengths": list(prototype.lengths),
        "stroke_width": prototype.stroke_width,
        "double_line_spacing": prototype.double_line_spacing,
        "attachment_indices": list(prototype.attachment_indices),
        "parameter_groups": dict(prototype.parameter_groups),
    }


def _prototype_from_snapshot(prototype_id: str, snapshot: dict[str, Any]) -> PathPrototype:
    return PathPrototype(
        prototype_id,
        tuple(AxisDirection[name] for name in snapshot["directions"]),
        tuple(float(value) for value in snapshot["lengths"]),
        float(snapshot["stroke_width"]),
        (
            float(snapshot["double_line_spacing"])
            if snapshot.get("double_line_spacing") is not None
            else None
        ),
        tuple(int(value) for value in snapshot.get("attachment_indices", [])),
        dict(snapshot.get("parameter_groups", {})),
    )


class TieOperator(RewriteOperator):
    rewrite_type = "tie"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if len(proposal.target_ids) < 2:
            return ["tie requires at least two instance targets"]
        instance_ids = [_resolve_instance_id(state, target) for target in proposal.target_ids]
        if any(instance_id is None for instance_id in instance_ids):
            return ["all targets must resolve to instance leaves"]
        if len(set(instance_ids)) != len(instance_ids):
            return ["tie targets must be distinct"]
        prototypes = [state.prototypes[state.instances[instance_id].prototype_id] for instance_id in instance_ids if instance_id]
        mode = proposal.metadata.get("mode", "full")
        if mode not in ("full", "partial"):
            return ["tie mode must be full or partial"]
        if mode == "full":
            if len({prototype.directions for prototype in prototypes}) != 1:
                return ["full tie requires identical canonical direction sequences"]
            if len({len(prototype.lengths) for prototype in prototypes}) != 1:
                return ["full tie requires corresponding segment counts"]
            spacing_presence = {prototype.double_line_spacing is None for prototype in prototypes}
            if len(spacing_presence) != 1:
                return ["full tie cannot mix single-line and double-line prototypes"]
        else:
            fields = proposal.metadata.get("fields")
            if not isinstance(fields, list) or not fields:
                return ["partial tie requires a non-empty fields list"]
            for field in fields:
                if field not in ("stroke_width", "double_line_spacing") and not (
                    isinstance(field, str) and field.startswith("lengths.")
                ):
                    return [f"unsupported partial tie field {field!r}"]
                if isinstance(field, str) and field.startswith("lengths."):
                    try:
                        index = int(field.split(".", 1)[1])
                    except ValueError:
                        return [f"invalid length field {field!r}"]
                    if any(index >= len(prototype.lengths) for prototype in prototypes):
                        return [f"length field {field!r} is out of range"]
        return []

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        instance_ids = [
            _resolve_instance_id(result, target) for target in proposal.target_ids
        ]
        assert all(instance_ids)
        resolved_ids = [instance_id for instance_id in instance_ids if instance_id]
        originals = {
            instance_id: _prototype_snapshot(
                result.prototypes[result.instances[instance_id].prototype_id]
            )
            for instance_id in resolved_ids
        }
        mode = str(proposal.metadata.get("mode", "full"))
        affected: list[str] = list(resolved_ids)

        if mode == "full":
            prototypes = [
                result.prototypes[result.instances[instance_id].prototype_id]
                for instance_id in resolved_ids
            ]
            prototype_id = unique_id(result.prototypes, "proto_tied")
            segment_count = len(prototypes[0].lengths)
            groups = {
                f"lengths.{index}": f"tie:{proposal.proposal_id}:length:{index}"
                for index in range(segment_count)
            }
            groups["stroke_width"] = f"tie:{proposal.proposal_id}:stroke_width"
            spacings = [
                prototype.double_line_spacing
                for prototype in prototypes
                if prototype.double_line_spacing is not None
            ]
            if spacings:
                groups["double_line_spacing"] = f"tie:{proposal.proposal_id}:spacing"
            tied = PathPrototype(
                prototype_id,
                prototypes[0].directions,
                tuple(
                    median(prototype.lengths[index] for prototype in prototypes)
                    for index in range(segment_count)
                ),
                median(prototype.stroke_width for prototype in prototypes),
                (median(spacings) if spacings else None),
                prototypes[0].attachment_indices,
                groups,
            )
            result.prototypes[prototype_id] = tied
            for instance_id in resolved_ids:
                result.instances[instance_id] = replace(
                    result.instances[instance_id], prototype_id=prototype_id
                )
            affected.append(prototype_id)
        else:
            fields = [str(field) for field in proposal.metadata["fields"]]
            for instance_id in resolved_ids:
                original = result.prototypes[result.instances[instance_id].prototype_id]
                prototype_id = unique_id(result.prototypes, f"{original.id}_partial_tie")
                groups = dict(original.parameter_groups)
                for field in fields:
                    groups[field] = f"tie:{proposal.proposal_id}:{field}"
                result.prototypes[prototype_id] = replace(
                    original, id=prototype_id, parameter_groups=groups
                )
                result.instances[instance_id] = replace(
                    result.instances[instance_id], prototype_id=prototype_id
                )
                affected.append(prototype_id)

        return self._finish(
            result,
            proposal,
            affected_ids=tuple(affected),
            details={
                "mode": mode,
                "fields": proposal.metadata.get("fields", []),
                "original_prototypes": originals,
            },
        )


class UntieOperator(RewriteOperator):
    rewrite_type = "untie"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if not proposal.target_ids:
            return ["untie requires at least one instance target"]
        instance_ids = [_resolve_instance_id(state, target) for target in proposal.target_ids]
        if any(instance_id is None for instance_id in instance_ids):
            return ["all targets must resolve to instance leaves"]
        return []

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        previous = state.rewrite_record or {}
        snapshots = (
            previous.get("original_prototypes", {})
            if previous.get("rewrite_type") == "tie"
            else {}
        )
        fields = proposal.metadata.get("fields")
        affected: list[str] = []
        restored = False
        for target in proposal.target_ids:
            instance_id = _resolve_instance_id(result, target)
            assert instance_id is not None
            current = result.prototypes[result.instances[instance_id].prototype_id]
            prototype_id = unique_id(result.prototypes, f"{current.id}_untied")
            if instance_id in snapshots:
                prototype = _prototype_from_snapshot(prototype_id, snapshots[instance_id])
                restored = True
            else:
                groups = dict(current.parameter_groups)
                if fields is None:
                    groups.clear()
                else:
                    for field in fields:
                        groups.pop(str(field), None)
                prototype = replace(current, id=prototype_id, parameter_groups=groups)
            result.prototypes[prototype_id] = prototype
            result.instances[instance_id] = replace(
                result.instances[instance_id], prototype_id=prototype_id
            )
            affected.extend((instance_id, prototype_id))
        return self._finish(
            result,
            proposal,
            affected_ids=tuple(affected),
            details={"restored_original_geometry": restored},
        )


class ReassignmentOperator(RewriteOperator):
    rewrite_type = "reassignment"

    def precondition_errors(self, state: ProgramState, proposal: RewriteProposal) -> list[str]:
        if len(proposal.target_ids) != 1:
            return ["reassignment requires one instance target"]
        instance_id = _resolve_instance_id(state, proposal.target_ids[0])
        if instance_id is None:
            return ["target must resolve to an instance leaf"]
        prototype_id = proposal.metadata.get("prototype_id")
        if not isinstance(prototype_id, str) or prototype_id not in state.prototypes:
            return ["metadata.prototype_id must name an existing prototype"]
        old = state.prototypes[state.instances[instance_id].prototype_id]
        new = state.prototypes[prototype_id]
        if not proposal.metadata.get("allow_shape_change", False) and old.directions != new.directions:
            return ["prototype direction sequences are incompatible"]
        return []

    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        result = self._prepare(state)
        instance_id = _resolve_instance_id(result, proposal.target_ids[0])
        assert instance_id is not None
        instance = result.instances[instance_id]
        transform_values = proposal.metadata.get("transform")
        transform = instance.transform
        if isinstance(transform_values, dict):
            transform = InstanceTransform(
                tx=float(transform_values.get("tx", transform.tx)),
                ty=float(transform_values.get("ty", transform.ty)),
                quarter_turns=int(transform_values.get("quarter_turns", transform.quarter_turns)),
                reflected=bool(transform_values.get("reflected", transform.reflected)),
                residual_dx=float(transform_values.get("residual_dx", transform.residual_dx)),
                residual_dy=float(transform_values.get("residual_dy", transform.residual_dy)),
            )
        prototype_id = str(proposal.metadata["prototype_id"])
        result.instances[instance_id] = replace(
            instance, prototype_id=prototype_id, transform=transform
        )
        return self._finish(
            result,
            proposal,
            affected_ids=(instance_id, prototype_id),
            details={"previous_prototype_id": instance.prototype_id},
        )
