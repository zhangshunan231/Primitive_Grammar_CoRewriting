"""Hard and differentiable rendering APIs."""

from keyfret.render.rasterizer import render_hard, save_hard_render
from keyfret.render.soft_stroke import SoftRender, TensorPath, render_soft_paths

__all__ = [
    "SoftRender",
    "TensorPath",
    "render_hard",
    "render_soft_paths",
    "save_hard_render",
]
