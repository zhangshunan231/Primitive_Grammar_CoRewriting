"""Shared structural utilities for concrete rewrites."""

from __future__ import annotations

from collections import Counter

from keyfret.program.types import NodeType, ProgramNode, ProgramState


def unique_id(existing: object, prefix: str) -> str:
    values = set(existing)
    index = 0
    while f"{prefix}_{index:04d}" in values:
        index += 1
    return f"{prefix}_{index:04d}"


def instance_node_id(state: ProgramState, instance_id: str) -> str | None:
    matches = [
        node_id
        for node_id, node in state.nodes.items()
        if node.node_type is NodeType.INSTANCE and node.params.get("instance_id") == instance_id
    ]
    return matches[0] if len(matches) == 1 else None


def resolve_node_id(state: ProgramState, target_id: str) -> str | None:
    if target_id in state.nodes:
        return target_id
    if target_id in state.instances:
        return instance_node_id(state, target_id)
    return None


def parent_map(state: ProgramState) -> dict[str, str]:
    return {
        child: node_id
        for node_id, node in state.nodes.items()
        for child in node.children
    }


def referenced_instance_ids(state: ProgramState) -> set[str]:
    return {
        str(node.params["instance_id"])
        for node in state.nodes.values()
        if node.node_type is NodeType.INSTANCE and "instance_id" in node.params
    }


def remove_unreferenced_instances(state: ProgramState) -> None:
    referenced = referenced_instance_ids(state)
    state.instances = {
        instance_id: instance
        for instance_id, instance in state.instances.items()
        if instance_id in referenced
    }


def remove_unreachable_nodes(state: ProgramState) -> None:
    reachable: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in reachable or node_id not in state.nodes:
            return
        reachable.add(node_id)
        for child in state.nodes[node_id].children:
            visit(child)

    visit(state.root_id)
    state.nodes = {node_id: node for node_id, node in state.nodes.items() if node_id in reachable}
    remove_unreferenced_instances(state)


def replace_siblings_with_node(
    state: ProgramState,
    left_id: str,
    right_id: str,
    replacement: ProgramNode,
) -> None:
    """Replace two sibling nodes, preserving their earliest child position."""

    parents = parent_map(state)
    left_parent, right_parent = parents.get(left_id), parents.get(right_id)
    if left_parent is None or left_parent != right_parent:
        raise ValueError("targets must be siblings")
    parent_id = left_parent
    parent = state.nodes[parent_id]
    if len(parent.children) == 2 and set(parent.children) == {left_id, right_id}:
        state.nodes[parent_id] = ProgramNode(
            parent_id, replacement.node_type, replacement.children, dict(replacement.params)
        )
        state.nodes.pop(replacement.id, None)
    else:
        children = list(parent.children)
        first = min(children.index(left_id), children.index(right_id))
        children = [child for child in children if child not in (left_id, right_id)]
        children.insert(first, replacement.id)
        state.nodes[replacement.id] = replacement
        state.nodes[parent_id] = ProgramNode(parent.id, parent.node_type, tuple(children), dict(parent.params))
    remove_unreachable_nodes(state)


def replace_sibling_set_with_node(
    state: ProgramState,
    target_ids: tuple[str, ...],
    replacement: ProgramNode,
) -> None:
    """Replace two or more siblings with one operator node."""

    if len(target_ids) < 2 or len(set(target_ids)) != len(target_ids):
        raise ValueError("replacement requires distinct sibling targets")
    parents = parent_map(state)
    parent_ids = {parents.get(target_id) for target_id in target_ids}
    if len(parent_ids) != 1 or None in parent_ids:
        raise ValueError("targets must share one parent")
    parent_id = next(iter(parent_ids))
    assert parent_id is not None
    parent = state.nodes[parent_id]
    targets = set(target_ids)
    if len(parent.children) == len(targets) and set(parent.children) == targets:
        state.nodes[parent_id] = ProgramNode(
            parent_id, replacement.node_type, replacement.children, dict(replacement.params)
        )
        state.nodes.pop(replacement.id, None)
    else:
        children = list(parent.children)
        first = min(children.index(target_id) for target_id in target_ids)
        children = [child for child in children if child not in targets]
        children.insert(first, replacement.id)
        state.nodes[replacement.id] = replacement
        state.nodes[parent_id] = ProgramNode(parent.id, parent.node_type, tuple(children), dict(parent.params))
    remove_unreachable_nodes(state)
