"""Optional spacing correction for tightly cropped orthogonal ornaments."""

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu


def _axis_centers(mask: np.ndarray) -> np.ndarray:
    # A stroke track occupies much more of a row than the gaps between tracks.
    runs = ndimage.find_objects(ndimage.label(mask.mean(axis=1) > 0.46)[0])
    centers = np.array(
        [(s.start + s.stop - 1) / 2 for (s,) in runs if s.stop - s.start >= 3]
    )
    pitch = len(mask) / max(1, len(centers))
    offsets = (centers + 0.5) / pitch - (np.arange(len(centers)) + 0.5)
    if (
        len(centers) < 3
        or pitch < 6
        or np.max(abs(offsets)) > 0.35
        or np.max(abs(np.diff(centers) / pitch - 1)) > 0.35
    ):
        raise ValueError("No regular grid detected. Try without --regularize-grid.")
    return centers


def regularize_grid(gray: np.ndarray) -> np.ndarray:
    """Sample observed links between adjacent tracks, then equalize spacing.

    Expects light strokes on a dark background before canvas padding. Each
    link is tested independently, including partial links at the crop edges.
    """
    mask = gray > threshold_otsu(gray)
    ys, xs = _axis_centers(mask), _axis_centers(mask.T)
    height, width = mask.shape
    dy, dx = height / len(ys), width / len(xs)
    rows = ((np.arange(len(ys)) + 0.5) * dy).astype(int)
    cols = ((np.arange(len(xs)) + 0.5) * dx).astype(int)
    lines = np.zeros_like(mask)

    def occupied(y, x):
        patch = mask[
            max(0, round(y - dy / 10)) : round(y + dy / 10) + 1,
            max(0, round(x - dx / 10)) : round(x + dx / 10) + 1,
        ]
        return patch.mean() > 0.5

    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            r, c = rows[i], cols[j]
            if j and occupied(y, (xs[j - 1] + x) / 2):
                lines[r, cols[j - 1] : c + 1] = True
            if i and occupied((ys[i - 1] + y) / 2, x):
                lines[rows[i - 1] : r + 1, c] = True
            if j == 0 and occupied(y, 0):
                lines[r, : c + 1] = True
            if j == len(xs) - 1 and occupied(y, width - 1):
                lines[r, c:] = True
            if i == 0 and occupied(0, x):
                lines[: r + 1, c] = True
            if i == len(ys) - 1 and occupied(height - 1, x):
                lines[r:, c] = True
    if not lines.any():
        raise ValueError("No grid links detected. Try without --regularize-grid.")
    # Standardize the stroke diameter to about one third of a grid pitch.
    radius = round(min(dx, dy) / 6)
    return (ndimage.distance_transform_edt(~lines) <= radius).astype(np.float32)
