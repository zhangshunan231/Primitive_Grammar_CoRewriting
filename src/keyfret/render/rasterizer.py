"""Deterministic supersampled hard renderer."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from keyfret.geometry.polyline import stroke_centerlines
from keyfret.program.executor import execute_program
from keyfret.program.types import ProgramState


def render_hard(
    state: ProgramState,
    *,
    width: int = 512,
    height: int = 512,
    supersampling: int = 4,
    foreground: int = 0,
    background: int = 255,
) -> Image.Image:
    """Render an antialiased grayscale image from a valid program."""

    if width <= 0 or height <= 0:
        raise ValueError("render dimensions must be positive")
    if supersampling < 1:
        raise ValueError("supersampling must be >= 1")
    scale_x, scale_y = width * supersampling, height * supersampling
    stroke_scale = min(scale_x, scale_y)
    image = Image.new("L", (scale_x, scale_y), color=background)
    draw = ImageDraw.Draw(image)
    for path in execute_program(state):
        line_width = max(1, round(path.stroke_width * stroke_scale))
        for centerline in stroke_centerlines(path.points, path.double_line_spacing):
            pixels = [(point.x * scale_x, point.y * scale_y) for point in centerline]
            draw.line(pixels, fill=foreground, width=line_width, joint="curve")
    if supersampling > 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image


def save_hard_render(state: ProgramState, path: str | Path, **kwargs: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    render_hard(state, **kwargs).save(target)
