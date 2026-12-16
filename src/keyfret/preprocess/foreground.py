"""Input loading, foreground-polarity detection, and soft segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu


ImageInput = str | Path | np.ndarray | Image.Image


def load_grayscale(image: ImageInput) -> np.ndarray:
    if isinstance(image, (str, Path)):
        array = np.asarray(Image.open(image).convert("L"), dtype=np.float32)
    elif isinstance(image, Image.Image):
        array = np.asarray(image.convert("L"), dtype=np.float32)
    else:
        array = np.asarray(image)
        if array.ndim == 3:
            if array.shape[2] == 4:
                array = array[..., :3]
            array = np.dot(array[..., :3], np.array([0.299, 0.587, 0.114]))
        array = array.astype(np.float32)
    if array.ndim != 2:
        raise ValueError("input image must be a 2D grayscale or 3D color array")
    if array.size == 0:
        raise ValueError("input image cannot be empty")
    maximum = float(np.nanmax(array))
    minimum = float(np.nanmin(array))
    if not np.isfinite(maximum) or not np.isfinite(minimum):
        raise ValueError("input image contains non-finite values")
    # Interpolation may introduce tiny excursions outside [0, 1]; only values
    # clearly in byte range should be rescaled by 255.
    if maximum > 1.5:
        array = np.clip(array, 0.0, 255.0) / 255.0
    return np.clip(array, 0.0, 1.0).astype(np.float32)


def infer_foreground_polarity(gray: np.ndarray) -> str:
    """Infer whether foreground strokes are darker or lighter than the border."""

    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    border_level = float(np.median(border))
    center_level = float(np.median(gray))
    if abs(border_level - center_level) < 0.03:
        # Sparse line art usually occupies the minority tail.
        low_tail = float(np.quantile(gray, 0.01))
        high_tail = float(np.quantile(gray, 0.99))
        return "dark" if border_level - low_tail >= high_tail - border_level else "light"
    return "dark" if border_level > center_level else "light"


def soft_foreground(
    gray: np.ndarray,
    *,
    polarity: str = "auto",
    softness: float = 0.04,
    mask: ImageInput | None = None,
) -> tuple[np.ndarray, str, float]:
    """Return a soft 0..1 foreground map, resolved polarity, and threshold."""

    if softness <= 0:
        raise ValueError("softness must be positive")
    resolved = infer_foreground_polarity(gray) if polarity == "auto" else polarity
    if resolved not in ("dark", "light"):
        raise ValueError("foreground polarity must be auto, dark, or light")
    if mask is not None:
        loaded_mask = load_grayscale(mask)
        if loaded_mask.shape != gray.shape:
            raise ValueError("mask and image dimensions differ")
        # A supplied mask is conventionally white foreground; accept binary
        # inverse masks by choosing the sparse side.
        hard = loaded_mask >= 0.5
        if hard.mean() > 0.5:
            hard = ~hard
        return hard.astype(np.float32), resolved, 0.5
    try:
        threshold = float(threshold_otsu(gray))
    except ValueError:
        threshold = float(np.mean(gray))
    signed = threshold - gray if resolved == "dark" else gray - threshold
    foreground = 1.0 / (1.0 + np.exp(-signed / softness))
    return foreground.astype(np.float32), resolved, threshold
