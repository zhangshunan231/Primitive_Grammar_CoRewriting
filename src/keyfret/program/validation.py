"""Static validation for executable programs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from keyfret.program.types import NodeType, ProgramNode, ProgramState


class ProgramValidationError(ValueError):
    """Raised when a program cannot be executed safely."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("Invalid program:\n- " + "\n- ".join(self.errors))


def _is_pair(value: object) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(item, (int, float)) for item in value)
    )


def _node_errors(node: ProgramNode, state: ProgramState) -> list[str]:
    errors: list[str] = []
    prefix = f"node {node.id!r}"
    expected_children = {
        NodeType.INSTANCE: 0,
        NodeType.CONNECT: 2,
        NodeType.TRANSFORM: 1,
        NodeType.REFLECT: 1,
        NodeType.REPEAT: 1,
        NodeType.ROTATE_REPEAT: 1,
        NodeType.NEST: 1,
    }
    if node.node_type in expected_children and len(node.children) != expected_children[node.node_type]:
        errors.append(
            f"{prefix} ({node.node_type.value}) requires "
            f"{expected_children[node.node_type]} child(ren)"
        )
    if node.node_type in (NodeType.COMPOSE, NodeType.GROUP) and not node.children:
        errors.append(f"{prefix} ({node.node_type.value}) cannot be empty")

    if node.node_type is NodeType.INSTANCE:
        instance_id = node.params.get("instance_id")
        if not isinstance(instance_id, str) or instance_id not in state.instances:
            errors.append(f"{prefix} references unknown instance {instance_id!r}")
    elif node.node_type is NodeType.TRANSFORM:
        if not _is_pair(node.params.get("translation", [0.0, 0.0])):
            errors.append(f"{prefix} has invalid translation")
        turns = node.params.get("quarter_turns", 0)
        if not isinstance(turns, int):
            errors.append(f"{prefix} quarter_turns must be an integer")
        if not isinstance(node.params.get("reflected", False), bool):
            errors.append(f"{prefix} reflected must be boolean")
    elif node.node_type is NodeType.REFLECT:
        if node.params.get("axis") not in ("horizontal", "vertical", "x", "y"):
            errors.append(f"{prefix} axis must be horizontal/vertical or x/y")
        if not isinstance(node.params.get("value"), (int, float)):
            errors.append(f"{prefix} reflection value must be numeric")
    elif node.node_type in (NodeType.REPEAT, NodeType.NEST):
        count = node.params.get("count")
        if not isinstance(count, int) or count < 2:
            errors.append(f"{prefix} count must be an integer >= 2")
        key = "displacement" if node.node_type is NodeType.REPEAT else "offset"
        if not _is_pair(node.params.get(key)):
            errors.append(f"{prefix} has invalid {key}")
    elif node.node_type is NodeType.ROTATE_REPEAT:
        count = node.params.get("count")
        if not isinstance(count, int) or count not in (2, 3, 4):
            errors.append(f"{prefix} count must be 2, 3, or 4")
        if not _is_pair(node.params.get("center")):
            errors.append(f"{prefix} has invalid center")
        step = node.params.get("step_quarter_turns")
        if not isinstance(step, int) or step % 4 == 0:
            errors.append(f"{prefix} step_quarter_turns must be a non-zero quarter-turn")
    return errors


def validate_program(state: ProgramState, *, raise_on_error: bool = False) -> list[str]:
    """Return all static errors, optionally raising one aggregate exception."""

    errors: list[str] = []
    if state.version != "0.1":
        errors.append(f"unsupported program version {state.version!r}")
    if state.root_id not in state.nodes:
        errors.append(f"root node {state.root_id!r} does not exist")

    for key, prototype in state.prototypes.items():
        prefix = f"prototype {key!r}"
        if key != prototype.id:
            errors.append(f"{prefix} has inconsistent id {prototype.id!r}")
        if not prototype.directions:
            errors.append(f"{prefix} must contain at least one segment")
        if len(prototype.directions) != len(prototype.lengths):
            errors.append(f"{prefix} direction and length counts differ")
        for index, length in enumerate(prototype.lengths):
            if length <= 0:
                errors.append(f"{prefix} segment {index} has non-positive length")
        for index, (left, right) in enumerate(zip(prototype.directions, prototype.directions[1:])):
            delta = (right.value - left.value) % 4
            if delta not in (1, 3):
                errors.append(f"{prefix} turn {index}->{index + 1} is not a 90-degree turn")
        if prototype.stroke_width <= 0:
            errors.append(f"{prefix} stroke_width must be positive")
        if prototype.double_line_spacing is not None and prototype.double_line_spacing <= 0:
            errors.append(f"{prefix} double_line_spacing must be positive")
        last_vertex = len(prototype.directions)
        for index in prototype.attachment_indices:
            if index < 0 or index > last_vertex:
                errors.append(f"{prefix} attachment index {index} is out of range")

    for key, instance in state.instances.items():
        prefix = f"instance {key!r}"
        if key != instance.id:
            errors.append(f"{prefix} has inconsistent id {instance.id!r}")
        if instance.prototype_id not in state.prototypes:
            errors.append(f"{prefix} references unknown prototype {instance.prototype_id!r}")
        if not isinstance(instance.transform.quarter_turns, int):
            errors.append(f"{prefix} quarter_turns must be an integer")

    for key, node in state.nodes.items():
        if key != node.id:
            errors.append(f"node {key!r} has inconsistent id {node.id!r}")
        errors.extend(_node_errors(node, state))
        for child in node.children:
            if child not in state.nodes:
                errors.append(f"node {key!r} references unknown child {child!r}")

    if state.root_id in state.nodes:
        colors: dict[str, int] = {}
        parent_counts: Counter[str] = Counter()

        def visit(node_id: str) -> None:
            color = colors.get(node_id, 0)
            if color == 1:
                errors.append(f"cycle detected at node {node_id!r}")
                return
            if color == 2 or node_id not in state.nodes:
                return
            colors[node_id] = 1
            for child in state.nodes[node_id].children:
                parent_counts[child] += 1
                visit(child)
            colors[node_id] = 2

        visit(state.root_id)
        unreachable = sorted(set(state.nodes) - set(colors))
        if unreachable:
            errors.append(f"unreachable nodes: {', '.join(unreachable)}")
        shared = sorted(node_id for node_id, count in parent_counts.items() if count > 1)
        if shared:
            errors.append(f"MVP derivation must be a tree; shared nodes: {', '.join(shared)}")

    if raise_on_error and errors:
        raise ProgramValidationError(errors)
    return errors
