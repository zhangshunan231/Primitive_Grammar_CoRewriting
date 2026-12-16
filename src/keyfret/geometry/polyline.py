"""Polyline offset operations."""

from __future__ import annotations

from math import hypot

from keyfret.program.types import Point2


def offset_polyline(points: tuple[Point2, ...], offset: float) -> tuple[Point2, ...]:
    """Offset an orthogonal polyline using simple miter joins."""

    if len(points) < 2:
        return points
    normals: list[tuple[float, float]] = []
    for start, end in zip(points, points[1:]):
        dx, dy = end.x - start.x, end.y - start.y
        length = hypot(dx, dy)
        if length == 0:
            raise ValueError("cannot offset a zero-length segment")
        normals.append((-dy / length, dx / length))

    shifted: list[Point2] = []
    for index, point in enumerate(points):
        if index == 0:
            nx, ny = normals[0]
        elif index == len(points) - 1:
            nx, ny = normals[-1]
        else:
            previous, following = normals[index - 1], normals[index]
            nx, ny = previous[0] + following[0], previous[1] + following[1]
        shifted.append(Point2(point.x + offset * nx, point.y + offset * ny))
    return tuple(shifted)


def stroke_centerlines(
    points: tuple[Point2, ...], double_line_spacing: float | None
) -> tuple[tuple[Point2, ...], ...]:
    if double_line_spacing is None:
        return (points,)
    half_spacing = double_line_spacing / 2.0
    return offset_polyline(points, half_spacing), offset_polyline(points, -half_spacing)
