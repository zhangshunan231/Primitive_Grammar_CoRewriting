"""Executable semantics for the program DSL."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isclose

from keyfret.program.types import NodeType, Point2, ProgramState
from keyfret.program.validation import validate_program


@dataclass(frozen=True, slots=True)
class RenderedPath:
    """One expanded center path in normalized image coordinates."""

    points: tuple[Point2, ...]
    stroke_width: float
    double_line_spacing: float | None = None
    source_instance_id: str | None = None
    source_leaf_id: str | None = None
    node_ancestors: tuple[str, ...] = ()
    operator_ancestors: tuple[str, ...] = ()
    occurrence_id: int | None = None


def _rotate_vector(x: float, y: float, quarter_turns: int) -> tuple[float, float]:
    # In image coordinates this is a visual clockwise rotation.
    for _ in range(quarter_turns % 4):
        x, y = -y, x
    return x, y


def _map_path(path: RenderedPath, function) -> RenderedPath:
    return replace(path, points=tuple(function(point) for point in path.points))


def _translate(path: RenderedPath, dx: float, dy: float) -> RenderedPath:
    return _map_path(path, lambda point: Point2(point.x + dx, point.y + dy))


def _transform_local(
    path: RenderedPath,
    *,
    tx: float,
    ty: float,
    quarter_turns: int,
    reflected: bool,
) -> RenderedPath:
    def apply(point: Point2) -> Point2:
        x = -point.x if reflected else point.x
        x, y = _rotate_vector(x, point.y, quarter_turns)
        return Point2(x + tx, y + ty)

    return _map_path(path, apply)


def _rotate_about(path: RenderedPath, center: tuple[float, float], turns: int) -> RenderedPath:
    cx, cy = center

    def apply(point: Point2) -> Point2:
        x, y = _rotate_vector(point.x - cx, point.y - cy, turns)
        return Point2(x + cx, y + cy)

    return _map_path(path, apply)


def _reflect(path: RenderedPath, axis: str, value: float) -> RenderedPath:
    if axis in ("vertical", "x"):
        return _map_path(path, lambda point: Point2(2.0 * value - point.x, point.y))
    return _map_path(path, lambda point: Point2(point.x, 2.0 * value - point.y))


def prototype_points(state: ProgramState, prototype_id: str) -> tuple[Point2, ...]:
    """Return a prototype's local vertices, starting at the local origin."""

    prototype = state.prototypes[prototype_id]
    points = [Point2(0.0, 0.0)]
    for direction, length in zip(prototype.directions, prototype.lengths):
        dx, dy = direction.vector
        previous = points[-1]
        points.append(Point2(previous.x + dx * length, previous.y + dy * length))
    return tuple(points)


def execute_program(
    state: ProgramState,
    *,
    root_id: str | None = None,
    validate: bool = True,
) -> list[RenderedPath]:
    """Expand the derivation tree into concrete normalized center paths."""

    if validate:
        validate_program(state, raise_on_error=True)

    def execute_node(
        node_id: str,
        node_ancestors: tuple[str, ...] = (),
        operator_ancestors: tuple[str, ...] = (),
    ) -> list[RenderedPath]:
        node = state.nodes[node_id]
        if node.node_type is NodeType.INSTANCE:
            instance = state.instances[node.params["instance_id"]]
            prototype = state.prototypes[instance.prototype_id]
            local_points = prototype_points(state, prototype.id)
            if instance.visible_segment_range is not None:
                start, end = instance.visible_segment_range
                start = max(0, min(int(start), len(local_points) - 2))
                end = max(start + 1, min(int(end), len(local_points) - 1))
                local_points = local_points[start : end + 1]
            base = RenderedPath(
                local_points,
                prototype.stroke_width,
                prototype.double_line_spacing,
                instance.id,
                node_id,
                node_ancestors,
                operator_ancestors,
            )
            transform = instance.transform
            return [
                _transform_local(
                    base,
                    tx=transform.tx + transform.residual_dx,
                    ty=transform.ty + transform.residual_dy,
                    quarter_turns=transform.quarter_turns,
                    reflected=transform.reflected,
                )
            ]

        next_node_ancestors = node_ancestors + (node_id,)
        next_operator_ancestors = operator_ancestors + (
            (node_id,)
            if node.node_type not in (NodeType.COMPOSE, NodeType.GROUP)
            else ()
        )
        child_paths = [
            execute_node(
                child,
                next_node_ancestors,
                next_operator_ancestors,
            )
            for child in node.children
        ]
        flattened = [path for paths in child_paths for path in paths]
        if node.node_type in (NodeType.COMPOSE, NodeType.CONNECT, NodeType.GROUP):
            return flattened
        if node.node_type is NodeType.TRANSFORM:
            dx, dy = node.params.get("translation", [0.0, 0.0])
            return [
                _transform_local(
                    path,
                    tx=float(dx),
                    ty=float(dy),
                    quarter_turns=int(node.params.get("quarter_turns", 0)),
                    reflected=bool(node.params.get("reflected", False)),
                )
                for path in flattened
            ]
        if node.node_type is NodeType.REFLECT:
            return [
                _reflect(path, str(node.params["axis"]), float(node.params["value"]))
                for path in flattened
            ]
        if node.node_type in (NodeType.REPEAT, NodeType.NEST):
            count = int(node.params["count"])
            key = "displacement" if node.node_type is NodeType.REPEAT else "offset"
            dx, dy = (float(value) for value in node.params[key])
            return [
                _translate(path, index * dx, index * dy)
                for index in range(count)
                for path in flattened
            ]
        if node.node_type is NodeType.ROTATE_REPEAT:
            count = int(node.params["count"])
            center = tuple(float(value) for value in node.params["center"])
            step = int(node.params["step_quarter_turns"])
            return [
                _rotate_about(path, center, index * step)
                for index in range(count)
                for path in flattened
            ]
        raise NotImplementedError(f"execution is not implemented for {node.node_type.value}")

    selected_root = root_id or state.root_id
    if selected_root not in state.nodes:
        raise KeyError(f"unknown execution root {selected_root!r}")
    paths = [
        replace(path, occurrence_id=index)
        for index, path in enumerate(execute_node(selected_root))
    ]
    for path in paths:
        for left, right in zip(path.points, path.points[1:]):
            if isclose(left.x, right.x) and isclose(left.y, right.y):
                raise ValueError("execution produced a zero-length segment")
    return paths
