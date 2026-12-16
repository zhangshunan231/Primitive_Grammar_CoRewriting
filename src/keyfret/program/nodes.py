"""Convenience constructors for well-shaped program nodes."""

from __future__ import annotations

from collections.abc import Iterable

from keyfret.program.types import NodeType, ProgramNode


def instance_node(node_id: str, instance_id: str) -> ProgramNode:
    return ProgramNode(node_id, NodeType.INSTANCE, params={"instance_id": instance_id})


def compose_node(node_id: str, children: Iterable[str]) -> ProgramNode:
    return ProgramNode(node_id, NodeType.COMPOSE, tuple(children))


def transform_node(
    node_id: str,
    child: str,
    *,
    translation: tuple[float, float] = (0.0, 0.0),
    quarter_turns: int = 0,
    reflected: bool = False,
) -> ProgramNode:
    return ProgramNode(
        node_id,
        NodeType.TRANSFORM,
        (child,),
        {
            "translation": list(translation),
            "quarter_turns": quarter_turns,
            "reflected": reflected,
        },
    )


def reflect_node(node_id: str, child: str, *, axis: str, value: float) -> ProgramNode:
    return ProgramNode(node_id, NodeType.REFLECT, (child,), {"axis": axis, "value": value})


def repeat_node(
    node_id: str,
    child: str,
    *,
    count: int,
    displacement: tuple[float, float],
) -> ProgramNode:
    return ProgramNode(
        node_id,
        NodeType.REPEAT,
        (child,),
        {"count": count, "displacement": list(displacement)},
    )


def rotate_repeat_node(
    node_id: str,
    child: str,
    *,
    count: int,
    center: tuple[float, float],
    step_quarter_turns: int = 1,
) -> ProgramNode:
    return ProgramNode(
        node_id,
        NodeType.ROTATE_REPEAT,
        (child,),
        {
            "count": count,
            "center": list(center),
            "step_quarter_turns": step_quarter_turns,
        },
    )
