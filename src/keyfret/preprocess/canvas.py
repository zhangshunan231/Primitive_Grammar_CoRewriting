"""Fit a rectified custom crop to the square coordinates used by Full V10."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu

from .foreground import ImageInput, infer_foreground_polarity, load_grayscale
from .grid import regularize_grid


@dataclass(frozen=True)
class CropGeometry:
    source_size: tuple[int, int]
    canvas_size: int
    # PIL crop convention, excluding the right and bottom edges.
    content_box: tuple[int, int, int, int]
    source_polarity: str
    binary: bool
    grid_regularized: bool = False


def normalize_crop(
    image: ImageInput, *, grid: bool = False
) -> tuple[np.ndarray, CropGeometry]:
    """Keep the aspect ratio and center the crop without stretching its strokes."""
    gray = load_grayscale(image)
    height, width = gray.shape
    lo, hi = gray.min(), gray.max()
    if lo == hi:
        raise ValueError("The input crop has no foreground contrast.")
    binary = bool(np.all((gray == lo) | (gray == hi)))
    polarity = infer_foreground_polarity(gray)
    source = (width, height)
    # Keep already prepared square observations at their working resolution.
    if width == height and width <= 512 and not grid:
        return gray, CropGeometry(
            source, width, (0, 0, width, height), polarity, binary
        )

    # Estimate polarity before adding the background. Use light strokes on a
    # dark canvas so the added margin cannot become a foreground rectangle.
    if polarity == "dark":
        gray = 1.0 - gray
    side = 392
    margin = 16 if width != height or grid else 0
    scale = (side - 2 * margin) / max(source)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    method = Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS
    resized = np.asarray(Image.fromarray(gray).resize((w, h), method)).clip(0, 1)
    if resized.min() == resized.max():
        raise ValueError("No contrast remains after resizing. Try a shorter crop.")
    if grid:
        resized = regularize_grid(resized)
        background = 0.0
    elif binary:
        resized = (resized == resized.max()).astype(np.float32)
        background = 0.0
    else:
        background = float(np.median(resized[resized <= threshold_otsu(resized)]))
    x, y = (side - w) // 2, (side - h) // 2
    canvas = np.full((side, side), background, dtype=np.float32)
    canvas[y : y + h, x : x + w] = resized
    return canvas, CropGeometry(
        source, side, (x, y, x + w, y + h), polarity, binary, grid
    )
