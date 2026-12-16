from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

CONNECTIVITY = np.ones((3, 3), dtype=bool)


def reject_weak_foreground(
    gray, foreground, polarity, otsu_threshold, *, recalibrate=False
):
    """Suppress spatially coherent weak foreground unsupported by a stroke core."""
    mask = foreground >= 0.5
    if not mask.any() or mask.all():
        return foreground, {"changed_pixels": 0}
    lightness = gray if polarity == "dark" else 1 - gray
    threshold = otsu_threshold if polarity == "dark" else 1 - otsu_threshold
    ink_level = float(np.median(lightness[mask]))
    strong_cutoff = ink_level + 0.38 * (threshold - ink_level)
    strong = mask & (lightness <= strong_cutoff)
    if not strong.any():
        return foreground, {"changed_pixels": 0}

    weak = mask & ~strong
    distance = ndimage.distance_transform_edt(~strong)
    labels, count = ndimage.label(weak, structure=CONNECTIVITY)
    size = np.bincount(labels.ravel(), minlength=count + 1)
    unsupported = np.bincount(labels[weak & (distance > 2)], minlength=count + 1)
    triggered = (unsupported >= 8) & (unsupported >= 0.22 * size)
    # Keep one working pixel next to the confident stroke as antialias support.
    suppress = triggered[labels] & (distance > 1)
    if not suppress.any():
        return foreground, {"changed_pixels": 0}
    neighborhood = (
        ndimage.binary_dilation(suppress, iterations=3) & ~mask & (distance > 1)
    )
    background_level = float(np.median(foreground[~mask]))
    corrected = foreground.copy()
    restored_threshold = threshold
    if recalibrate:
        # A patch can move the global threshold and create false ink outside
        # the patch. Estimate it again after replacing the suspected pixels.
        trusted_background = foreground < 0.15
        indices = ndimage.distance_transform_edt(
            ~trusted_background, return_distances=False, return_indices=True
        )
        proxy = lightness.copy()
        proxy[suppress] = lightness[tuple(indices[:, suppress])]
        proxy[neighborhood] = (
            0.5 * proxy[neighborhood] + 0.5 * lightness[tuple(indices[:, neighborhood])]
        )
        lower = threshold - 0.10 * (threshold - ink_level)
        restored_threshold = float(np.clip(threshold_otsu(proxy), lower, threshold))
        corrected = (1 / (1 + np.exp((proxy - restored_threshold) / 0.04))).astype(
            np.float32
        )
    else:
        corrected[suppress] = np.minimum(
            corrected[suppress], max(0.05, background_level)
        )
        corrected[neighborhood] = np.minimum(
            corrected[neighborhood],
            0.5 * corrected[neighborhood] + 0.5 * background_level,
        )
    return corrected, {
        "changed_pixels": int(np.count_nonzero(corrected != foreground)),
        "removed_foreground_pixels": int(suppress.sum()),
        "triggered_components": int(triggered.sum()),
        "strong_cutoff": float(strong_cutoff),
        "threshold_shift": float(restored_threshold - threshold),
    }
