"""Stable JSON serialization for the version 0.1 program schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from keyfret.program.types import (
    AxisDirection,
    InstanceTransform,
    NodeType,
    PathPrototype,
    PrimitiveInstance,
    ProgramNode,
    ProgramState,
)
from keyfret.program.validation import validate_program


_SINGLE_CHILD_TYPES = {
    NodeType.TRANSFORM,
    NodeType.REFLECT,
    NodeType.REPEAT,
    NodeType.ROTATE_REPEAT,
    NodeType.NEST,
}


def program_to_dict(state: ProgramState, *, include_runtime: bool = False) -> dict[str, Any]:
    prototypes: dict[str, Any] = {}
    for prototype_id, prototype in state.prototypes.items():
        item: dict[str, Any] = {
            "directions": [direction.name for direction in prototype.directions],
            "lengths": list(prototype.lengths),
            "stroke_width": prototype.stroke_width,
        }
        if prototype.double_line_spacing is not None:
            item["double_line_spacing"] = prototype.double_line_spacing
        if prototype.attachment_indices:
            item["attachment_indices"] = list(prototype.attachment_indices)
        if prototype.parameter_groups:
            item["parameter_groups"] = dict(prototype.parameter_groups)
        prototypes[prototype_id] = item

    instances: dict[str, Any] = {}
    for instance_id, instance in state.instances.items():
        transform = instance.transform
        transform_data: dict[str, Any] = {
            "tx": transform.tx,
            "ty": transform.ty,
            "quarter_turns": transform.quarter_turns % 4,
            "reflected": transform.reflected,
        }
        if transform.residual_dx:
            transform_data["residual_dx"] = transform.residual_dx
        if transform.residual_dy:
            transform_data["residual_dy"] = transform.residual_dy
        item = {"prototype_id": instance.prototype_id, "transform": transform_data}
        if instance.source_support_ids:
            item["source_support_ids"] = list(instance.source_support_ids)
        if instance.boundary_truncated:
            item["boundary_truncated"] = True
            item["boundary_sides"] = list(instance.boundary_sides)
        if instance.boundary_touching:
            item["boundary_touching"] = True
        if instance.visible_segment_range is not None:
            item["visible_segment_range"] = list(instance.visible_segment_range)
        instances[instance_id] = item

    nodes: dict[str, Any] = {}
    for node_id, node in state.nodes.items():
        item = {"type": node.node_type.value, **node.params}
        if node.node_type in _SINGLE_CHILD_TYPES and len(node.children) == 1:
            item["child"] = node.children[0]
        elif node.children:
            item["children"] = list(node.children)
        nodes[node_id] = item

    result: dict[str, Any] = {
        "version": state.version,
        "prototypes": prototypes,
        "instances": instances,
        "nodes": nodes,
        "root_id": state.root_id,
    }
    if state.active_cover_ids:
        result["active_cover_ids"] = sorted(state.active_cover_ids)
    if state.primitive_graph_version:
        result["primitive_graph_version"] = state.primitive_graph_version
    if include_runtime:
        result["runtime"] = {
            "energy": state.energy,
            "loss_terms": state.loss_terms,
            "structural_signature": state.structural_signature,
            "search_depth": state.search_depth,
            "parent_state_id": state.parent_state_id,
            "rewrite_record": state.rewrite_record,
        }
    return result


def program_from_dict(data: dict[str, Any], *, validate: bool = True) -> ProgramState:
    prototypes = {
        prototype_id: PathPrototype(
            id=prototype_id,
            directions=tuple(AxisDirection[item] for item in item["directions"]),
            lengths=tuple(float(value) for value in item["lengths"]),
            stroke_width=float(item["stroke_width"]),
            double_line_spacing=(
                float(item["double_line_spacing"])
                if item.get("double_line_spacing") is not None
                else None
            ),
            attachment_indices=tuple(int(value) for value in item.get("attachment_indices", [])),
            parameter_groups=dict(item.get("parameter_groups", {})),
        )
        for prototype_id, item in data.get("prototypes", {}).items()
    }
    instances = {}
    for instance_id, item in data.get("instances", {}).items():
        raw = item.get("transform", {})
        instances[instance_id] = PrimitiveInstance(
            id=instance_id,
            prototype_id=item["prototype_id"],
            transform=InstanceTransform(
                tx=float(raw.get("tx", 0.0)),
                ty=float(raw.get("ty", 0.0)),
                quarter_turns=int(raw.get("quarter_turns", 0)),
                reflected=bool(raw.get("reflected", False)),
                residual_dx=float(raw.get("residual_dx", 0.0)),
                residual_dy=float(raw.get("residual_dy", 0.0)),
            ),
            source_support_ids=tuple(item.get("source_support_ids", [])),
            boundary_truncated=bool(item.get("boundary_truncated", False)),
            boundary_sides=tuple(item.get("boundary_sides", [])),
            visible_segment_range=(
                tuple(int(value) for value in item["visible_segment_range"])
                if item.get("visible_segment_range") is not None
                else None
            ),
            boundary_touching=bool(item.get("boundary_touching", False)),
        )

    nodes = {}
    for node_id, item in data.get("nodes", {}).items():
        node_type = NodeType(item["type"])
        if "child" in item:
            children = (item["child"],)
        else:
            children = tuple(item.get("children", []))
        params = {key: value for key, value in item.items() if key not in {"type", "child", "children"}}
        nodes[node_id] = ProgramNode(node_id, node_type, children, params)

    runtime = data.get("runtime", {})
    state = ProgramState(
        prototypes=prototypes,
        instances=instances,
        nodes=nodes,
        root_id=data["root_id"],
        active_cover_ids=set(data.get("active_cover_ids", [])),
        primitive_graph_version=int(data.get("primitive_graph_version", 0)),
        energy=runtime.get("energy"),
        loss_terms=dict(runtime.get("loss_terms", {})),
        structural_signature=runtime.get("structural_signature"),
        search_depth=int(runtime.get("search_depth", 0)),
        parent_state_id=runtime.get("parent_state_id"),
        rewrite_record=runtime.get("rewrite_record"),
        version=str(data.get("version", "0.1")),
    )
    if validate:
        validate_program(state, raise_on_error=True)
    return state


def save_program(state: ProgramState, path: str | Path, *, include_runtime: bool = False) -> None:
    validate_program(state, raise_on_error=True)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(program_to_dict(state, include_runtime=include_runtime), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_program(path: str | Path, *, validate: bool = True) -> ProgramState:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError("program JSON root must be an object")
    return program_from_dict(data, validate=validate)
