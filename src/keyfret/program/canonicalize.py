"""Program normalization, deterministic signatures, and complexity counts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from typing import Any

from keyfret.program.types import InstanceTransform, NodeType, ProgramNode, ProgramState
from keyfret.program.validation import validate_program


GRAMMAR_OPERATOR_TYPES = frozenset(
    {
        NodeType.CONNECT,
        NodeType.TRANSFORM,
        NodeType.REFLECT,
        NodeType.REPEAT,
        NodeType.ROTATE_REPEAT,
        NodeType.NEST,
    }
)


def _remove_unreachable_nodes(state: ProgramState) -> None:
    reachable: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in reachable or node_id not in state.nodes:
            return
        reachable.add(node_id)
        for child in state.nodes[node_id].children:
            visit(child)

    visit(state.root_id)
    state.nodes = {node_id: node for node_id, node in state.nodes.items() if node_id in reachable}
    referenced = {
        str(node.params["instance_id"])
        for node in state.nodes.values()
        if node.node_type is NodeType.INSTANCE and "instance_id" in node.params
    }
    state.instances = {
        instance_id: instance
        for instance_id, instance in state.instances.items()
        if instance_id in referenced
    }


def _quantize(value: Any, precision: int) -> Any:
    if isinstance(value, float):
        rounded = round(value, precision)
        return 0.0 if rounded == -0.0 else rounded
    if isinstance(value, list):
        return [_quantize(item, precision) for item in value]
    if isinstance(value, tuple):
        return tuple(_quantize(item, precision) for item in value)
    if isinstance(value, dict):
        return {key: _quantize(item, precision) for key, item in value.items()}
    return value


def node_structural_signature(state: ProgramState, node_id: str) -> str:
    node = state.nodes[node_id]
    if node.node_type is NodeType.INSTANCE:
        instance = state.instances[node.params["instance_id"]]
        prototype = state.prototypes[instance.prototype_id]
        directions = "".join(direction.name[0] for direction in prototype.directions)
        # Group names contain proposal IDs and are therefore not canonical.
        # The participating fields are structural; cross-prototype sharing is
        # encoded separately by structural_signature below.
        groups = tuple(sorted(prototype.parameter_groups))
        return (
            f"instance({directions};q={instance.transform.quarter_turns % 4};"
            f"r={int(instance.transform.reflected)};groups={groups})"
        )
    children = [node_structural_signature(state, child) for child in node.children]
    if node.node_type in (NodeType.COMPOSE, NodeType.GROUP):
        children.sort()
    discrete = ""
    if node.node_type in (NodeType.REPEAT, NodeType.NEST, NodeType.ROTATE_REPEAT):
        discrete += f";count={node.params.get('count')}"
    if node.node_type is NodeType.ROTATE_REPEAT:
        discrete += f";step={int(node.params.get('step_quarter_turns', 0)) % 4}"
    if node.node_type is NodeType.REFLECT:
        discrete += f";axis={node.params.get('axis')}"
    if node.node_type is NodeType.TRANSFORM:
        discrete += (
            f";q={int(node.params.get('quarter_turns', 0)) % 4};"
            f"r={int(bool(node.params.get('reflected', False)))}"
        )
    if node.node_type is NodeType.CONNECT:
        discrete += (
            f";a={node.params.get('endpoint_a', 'end')};"
            f"b={node.params.get('endpoint_b', 'start')}"
        )
    return f"{node.node_type.value}({','.join(children)}{discrete})"


def structural_signature(state: ProgramState) -> str:
    readable = node_structural_signature(state, state.root_id)
    reference_counts: dict[str, int] = {prototype_id: 0 for prototype_id in state.prototypes}
    for instance in state.instances.values():
        reference_counts[instance.prototype_id] = reference_counts.get(instance.prototype_id, 0) + 1

    def prototype_descriptor(prototype_id: str) -> tuple:
        prototype = state.prototypes[prototype_id]
        return (
            tuple(direction.name for direction in prototype.directions),
            len(prototype.lengths),
            prototype.double_line_spacing is not None,
            tuple(prototype.attachment_indices),
            tuple(sorted(prototype.parameter_groups)),
        )

    # A multiset of prototype descriptors and reference counts captures the
    # assignment partition without depending on generated IDs or floats.
    prototype_partitions = sorted(
        (prototype_descriptor(prototype_id), reference_counts.get(prototype_id, 0))
        for prototype_id in state.prototypes
    )
    group_members: dict[str, list[tuple[tuple, str]]] = {}
    for prototype_id, prototype in state.prototypes.items():
        descriptor = prototype_descriptor(prototype_id)
        for field_name, group_id in prototype.parameter_groups.items():
            group_members.setdefault(group_id, []).append((descriptor, field_name))
    group_partitions = sorted(tuple(sorted(members)) for members in group_members.values())
    readable += f"|prototypes={prototype_partitions}|groups={group_partitions}"
    return sha256(readable.encode("utf-8")).hexdigest()


def _linear_transform(quarter_turns: int, reflected: bool) -> tuple[tuple[int, int], tuple[int, int]]:
    columns = []
    for x, y in ((1, 0), (0, 1)):
        if reflected:
            x = -x
        for _ in range(quarter_turns % 4):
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


def _discrete_from_matrix(matrix) -> tuple[int, bool]:
    for reflected in (False, True):
        for turns in range(4):
            if _linear_transform(turns, reflected) == matrix:
                return turns, reflected
    raise ValueError("matrix is not an orthogonal quarter-turn/reflection")


def canonicalize_program(state: ProgramState, *, precision: int = 8) -> ProgramState:
    result = deepcopy(state)
    _remove_unreachable_nodes(result)

    changed = True
    while changed:
        changed = False
        parents = {child: node_id for node_id, node in result.nodes.items() for child in node.children}
        for node_id, node in list(result.nodes.items()):
            if node.node_type is NodeType.COMPOSE:
                flattened: list[str] = []
                for child_id in node.children:
                    child = result.nodes[child_id]
                    if child.node_type is NodeType.COMPOSE:
                        flattened.extend(child.children)
                        changed = True
                    else:
                        flattened.append(child_id)
                if tuple(flattened) != node.children:
                    result.nodes[node_id] = ProgramNode(node_id, NodeType.COMPOSE, tuple(flattened), dict(node.params))
                    node = result.nodes[node_id]
                if len(node.children) == 1:
                    child = result.nodes[node.children[0]]
                    result.nodes[node_id] = ProgramNode(node_id, child.node_type, child.children, dict(child.params))
                    changed = True
                    continue
            if node.node_type is NodeType.GROUP and len(node.children) == 1:
                child = result.nodes[node.children[0]]
                result.nodes[node_id] = ProgramNode(node_id, child.node_type, child.children, dict(child.params))
                changed = True
                continue
            if node.node_type in (NodeType.REPEAT, NodeType.NEST) and int(node.params.get("count", 2)) == 1:
                child = result.nodes[node.children[0]]
                result.nodes[node_id] = ProgramNode(node_id, child.node_type, child.children, dict(child.params))
                changed = True
                continue
            if node.node_type is NodeType.REPEAT and len(node.children) == 1:
                child = result.nodes[node.children[0]]
                if child.node_type is NodeType.REPEAT:
                    inner_count = int(child.params["count"])
                    inner_displacement = tuple(float(value) for value in child.params["displacement"])
                    outer_displacement = tuple(float(value) for value in node.params["displacement"])
                    expected = tuple(inner_count * value for value in inner_displacement)
                    if all(abs(left - right) <= 10 ** (-precision) for left, right in zip(outer_displacement, expected)):
                        result.nodes[node_id] = ProgramNode(
                            node_id,
                            NodeType.REPEAT,
                            child.children,
                            {
                                "count": int(node.params["count"]) * inner_count,
                                "displacement": list(inner_displacement),
                            },
                        )
                        changed = True
                        continue
            if node.node_type is NodeType.TRANSFORM and len(node.children) == 1:
                child = result.nodes[node.children[0]]
                if child.node_type is NodeType.TRANSFORM:
                    outer_matrix = _linear_transform(
                        int(node.params.get("quarter_turns", 0)), bool(node.params.get("reflected", False))
                    )
                    inner_matrix = _linear_transform(
                        int(child.params.get("quarter_turns", 0)), bool(child.params.get("reflected", False))
                    )
                    matrix = _matmul(outer_matrix, inner_matrix)
                    turns, reflected = _discrete_from_matrix(matrix)
                    inner_t = tuple(child.params.get("translation", (0.0, 0.0)))
                    outer_t = tuple(node.params.get("translation", (0.0, 0.0)))
                    mapped = _matvec(outer_matrix, inner_t)
                    params = {
                        "translation": [mapped[0] + outer_t[0], mapped[1] + outer_t[1]],
                        "quarter_turns": turns,
                        "reflected": reflected,
                    }
                    result.nodes[node_id] = ProgramNode(node_id, NodeType.TRANSFORM, child.children, params)
                    changed = True
                    continue
        _remove_unreachable_nodes(result)

    # Canonical unordered child ordering is based only on discrete structure.
    for node_id, node in list(result.nodes.items()):
        params = _quantize(dict(node.params), precision)
        if node.node_type is NodeType.TRANSFORM:
            params["quarter_turns"] = int(params.get("quarter_turns", 0)) % 4
        if node.node_type is NodeType.ROTATE_REPEAT:
            params["step_quarter_turns"] = int(params["step_quarter_turns"]) % 4
        children = node.children
        if node.node_type in (NodeType.COMPOSE, NodeType.GROUP):
            children = tuple(sorted(children, key=lambda child: node_structural_signature(result, child)))
        result.nodes[node_id] = ProgramNode(node_id, node.node_type, children, params)

    result.prototypes = {
        prototype_id: replace(
            prototype,
            lengths=tuple(round(value, precision) for value in prototype.lengths),
            stroke_width=round(prototype.stroke_width, precision),
            double_line_spacing=(
                round(prototype.double_line_spacing, precision)
                if prototype.double_line_spacing is not None
                else None
            ),
        )
        for prototype_id, prototype in result.prototypes.items()
        if any(instance.prototype_id == prototype_id for instance in result.instances.values())
    }
    result.instances = {
        instance_id: replace(
            instance,
            transform=InstanceTransform(
                tx=round(instance.transform.tx, precision),
                ty=round(instance.transform.ty, precision),
                quarter_turns=instance.transform.quarter_turns % 4,
                reflected=instance.transform.reflected,
                residual_dx=round(instance.transform.residual_dx, precision),
                residual_dy=round(instance.transform.residual_dy, precision),
            ),
        )
        for instance_id, instance in result.instances.items()
    }
    result.structural_signature = structural_signature(result)
    validate_program(result, raise_on_error=True)
    return result


def count_free_parameters(state: ProgramState) -> int:
    """Count continuous scalar degrees of freedom, respecting tie groups."""

    independent: set[str] = set()
    for prototype_id, prototype in state.prototypes.items():
        for index in range(len(prototype.lengths)):
            group = prototype.parameter_groups.get(f"lengths.{index}")
            independent.add(f"group:{group}" if group else f"{prototype_id}:length:{index}")
        group = prototype.parameter_groups.get("stroke_width")
        independent.add(f"group:{group}" if group else f"{prototype_id}:stroke_width")
        if prototype.double_line_spacing is not None:
            group = prototype.parameter_groups.get("double_line_spacing")
            independent.add(f"group:{group}" if group else f"{prototype_id}:spacing")
    count = len(independent) + 4 * len(state.instances)
    for node in state.nodes.values():
        if node.node_type in (NodeType.REPEAT, NodeType.NEST, NodeType.TRANSFORM):
            count += 2
        elif node.node_type is NodeType.REFLECT:
            count += 1
        elif node.node_type is NodeType.ROTATE_REPEAT:
            count += 2
    return count


def count_operators(state: ProgramState) -> int:
    """Count semantic grammar operators, excluding structural containers."""

    return sum(
        node.node_type in GRAMMAR_OPERATOR_TYPES for node in state.nodes.values()
    )
