"""SVG export backed by the same expanded geometry as raster rendering."""

from __future__ import annotations

from html import escape
from pathlib import Path

from keyfret.geometry.polyline import stroke_centerlines
from keyfret.program.executor import execute_program
from keyfret.program.types import ProgramState


def program_to_svg(
    state: ProgramState,
    *,
    width: int = 512,
    height: int = 512,
    stroke: str = "black",
    background: str = "white",
) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        f'  <rect width="100%" height="100%" fill="{escape(background)}"/>',
    ]
    stroke_scale = min(width, height)
    expanded_paths = execute_program(state)
    for path in expanded_paths:
        instance = state.instances.get(path.source_instance_id or "")
        prototype_id = instance.prototype_id if instance is not None else ""
        # Touching the pattern bounding box is only a necessary cue.  The
        # search marks an occurrence as truncated only after prefix/suffix
        # compatibility with a complete prototype has been established.  Do
        # not infer truncation from the expanded path's position here: a
        # complete unit can legitimately lie on the bbox boundary.
        visible_boundary_sides = ()
        if instance is not None and (
            instance.boundary_truncated or instance.visible_segment_range is not None
        ):
            visible_boundary_sides = tuple(instance.boundary_sides)
        boundary = bool(visible_boundary_sides)
        boundary_sides = ",".join(visible_boundary_sides)
        for centerline in stroke_centerlines(path.points, path.double_line_spacing):
            coords = " ".join(f"{point.x * width:.6g},{point.y * height:.6g}" for point in centerline)
            metadata = (
                f' data-instance-id="{escape(path.source_instance_id or "")}"'
                f' data-prototype-id="{escape(prototype_id)}"'
                f' data-boundary-truncated="{str(boundary).lower()}"'
                f' data-boundary-sides="{escape(boundary_sides)}"'
            )
            lines.append(
                f'  <polyline points="{coords}" fill="none" stroke="{escape(stroke)}" '
                f'stroke-width="{path.stroke_width * stroke_scale:.6g}" '
                f'stroke-linecap="round" stroke-linejoin="round"{metadata}/>'
            )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def save_svg(state: ProgramState, path: str | Path, **kwargs: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(program_to_svg(state, **kwargs), encoding="utf-8")
