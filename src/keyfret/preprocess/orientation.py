"""Dominant orthogonal orientation estimation and canonical rotation."""

from __future__ import annotations

from math import pi

import numpy as np
from scipy import ndimage


def estimate_orthogonal_rotation(foreground: np.ndarray, *, gradient_floor: float = 1e-4) -> float:
    """Estimate line rotation modulo 90 degrees in image coordinates.

    Positive angles are visually clockwise. Gradient normals are converted to
    line orientations and pooled with a fourth circular moment so horizontal
    and vertical strokes reinforce one another.
    """

    smooth = ndimage.gaussian_filter(foreground.astype(np.float64), sigma=1.0)
    gy = ndimage.sobel(smooth, axis=0, mode="reflect")
    gx = ndimage.sobel(smooth, axis=1, mode="reflect")
    magnitude = np.hypot(gx, gy)
    keep = magnitude > max(gradient_floor, float(np.quantile(magnitude, 0.7)))
    if not np.any(keep):
        return 0.0
    normal_angle = np.arctan2(gy[keep], gx[keep])
    line_angle = normal_angle + pi / 2.0
    weights = magnitude[keep] ** 2
    moment = np.sum(weights * np.exp(4j * line_angle))
    if abs(moment) < 1e-12:
        return 0.0
    angle = float(np.angle(moment) / 4.0)
    # Canonical representative in [-pi/4, pi/4).
    return (angle + pi / 4.0) % (pi / 2.0) - pi / 4.0


def rotate_to_canonical(
    array: np.ndarray,
    rotation_rad: float,
    *,
    order: int = 1,
    cval: float = 0.0,
) -> np.ndarray:
    """Undo an image-coordinate clockwise rotation without changing canvas size."""

    # scipy's positive angle is counter-clockwise in displayed image space.
    result = ndimage.rotate(
        array,
        np.degrees(rotation_rad),
        reshape=False,
        order=order,
        mode="constant",
        cval=cval,
        prefilter=order > 1,
    )
    return result.astype(array.dtype, copy=False)
