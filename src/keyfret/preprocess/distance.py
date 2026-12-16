"""Fixed distance and edge maps for observations."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def foreground_distance(binary_foreground: np.ndarray) -> np.ndarray:
    scale = float(max(binary_foreground.shape))
    return (ndimage.distance_transform_edt(binary_foreground) / scale).astype(np.float32)


def centerline_distance(centerline_mask: np.ndarray) -> np.ndarray:
    scale = float(max(centerline_mask.shape))
    return (ndimage.distance_transform_edt(~centerline_mask.astype(bool)) / scale).astype(np.float32)


def soft_edge_map(foreground: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(foreground, axis=1, mode="reflect")
    gy = ndimage.sobel(foreground, axis=0, mode="reflect")
    edge = np.hypot(gx, gy)
    maximum = float(edge.max())
    if maximum > 0:
        edge /= maximum
    return edge.astype(np.float32)
