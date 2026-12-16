"""End-to-end M2 preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.morphology import disk
from skimage.transform import resize

from keyfret.preprocess.distance import centerline_distance, foreground_distance, soft_edge_map
from keyfret.preprocess.foreground import ImageInput, load_grayscale, soft_foreground
from keyfret.preprocess.orientation import estimate_orthogonal_rotation, rotate_to_canonical
from keyfret.preprocess.skeleton import SkeletonFeatures, extract_skeleton_features
from keyfret.program.types import Point2


@dataclass(frozen=True)
class PreprocessConfig:
    foreground_polarity: str = "auto"
    foreground_softness: float = 0.04
    foreground_threshold: float = 0.5
    skeleton_sampling_step: float = 0.01
    min_component_size: int = 8
    skeleton_closing_radius: int = 0
    skeleton_opening_radius: int = 0
    clear_border_components: bool = False
    max_size: int = 512
    adaptive_min_foreground_extent_px: int = 32
    assume_rectified: bool = False


@dataclass(frozen=True)
class ObservationFeatures:
    image: np.ndarray
    foreground: np.ndarray
    edge_map: np.ndarray
    distance_transform: np.ndarray
    centerline_mask: np.ndarray
    centerline_points: np.ndarray
    centerline_distance: np.ndarray
    dominant_rotation_rad: float
    endpoints: tuple[Point2, ...]
    junctions: tuple[Point2, ...]
    breakpoint_candidates: tuple[Point2, ...]
    skeleton_chains: tuple[tuple[tuple[int, int], ...], ...]
    foreground_polarity: str


def preprocess_image(
    image: ImageInput,
    *,
    mask: ImageInput | None = None,
    config: PreprocessConfig | None = None,
    foreground_model=soft_foreground,
) -> ObservationFeatures:
    resolved = config or PreprocessConfig()
    gray = load_grayscale(image)
    foreground, polarity, _ = foreground_model(
        gray,
        polarity=resolved.foreground_polarity,
        softness=resolved.foreground_softness,
        mask=mask,
    )
    binary = foreground >= resolved.foreground_threshold
    rows, columns = np.nonzero(binary)
    if len(rows) and resolved.adaptive_min_foreground_extent_px > 0:
        foreground_height = int(rows.max() - rows.min() + 1)
        foreground_width = int(columns.max() - columns.min() + 1)
        minor_extent = min(foreground_height, foreground_width)
        current_max = max(gray.shape)
        if minor_extent < resolved.adaptive_min_foreground_extent_px and current_max < resolved.max_size:
            required_scale = resolved.adaptive_min_foreground_extent_px / max(1, minor_extent)
            allowed_scale = resolved.max_size / current_max
            scale = min(required_scale, allowed_scale)
            if scale > 1.0 + 1e-6:
                output_shape = tuple(max(1, int(round(value * scale))) for value in gray.shape)
                gray = resize(
                    gray,
                    output_shape,
                    order=1,
                    mode="edge",
                    preserve_range=True,
                    anti_aliasing=False,
                ).astype(np.float32)
                foreground = resize(
                    foreground,
                    output_shape,
                    order=1,
                    mode="constant",
                    cval=0.0,
                    preserve_range=True,
                    anti_aliasing=False,
                ).astype(np.float32)
    rotation = 0.0 if resolved.assume_rectified else estimate_orthogonal_rotation(foreground)
    if abs(rotation) > 1e-6:
        background = 1.0 if polarity == "dark" else 0.0
        gray = rotate_to_canonical(gray, rotation, order=1, cval=background)
        foreground = rotate_to_canonical(foreground, rotation, order=1, cval=0.0)
    foreground = np.clip(foreground, 0.0, 1.0).astype(np.float32)
    binary = foreground >= resolved.foreground_threshold

    # Relief photographs often contain textured shadows along an otherwise
    # continuous recessed stroke.  Optional morphology is applied only to the
    # binary observation used for skeleton extraction; the original soft
    # foreground remains available for raster-aware scoring.
    if resolved.skeleton_closing_radius > 0:
        binary = ndimage.binary_closing(
            binary,
            structure=disk(resolved.skeleton_closing_radius),
        )
    if resolved.skeleton_opening_radius > 0:
        binary = ndimage.binary_opening(
            binary,
            structure=disk(resolved.skeleton_opening_radius),
        )
    if resolved.clear_border_components:
        labels, _ = ndimage.label(binary)
        border_labels = np.unique(
            np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
        )
        border_labels = border_labels[border_labels != 0]
        if border_labels.size:
            binary = binary & ~np.isin(labels, border_labels)

    skeleton: SkeletonFeatures = extract_skeleton_features(
        binary.astype(np.float32),
        threshold=0.5,
        min_component_size=resolved.min_component_size,
        sampling_step=resolved.skeleton_sampling_step,
    )
    return ObservationFeatures(
        image=gray.astype(np.float32),
        foreground=foreground,
        edge_map=soft_edge_map(foreground),
        distance_transform=foreground_distance(binary),
        centerline_mask=skeleton.mask,
        centerline_points=skeleton.points,
        centerline_distance=centerline_distance(skeleton.mask),
        dominant_rotation_rad=rotation,
        endpoints=skeleton.endpoints,
        junctions=skeleton.junctions,
        breakpoint_candidates=skeleton.breakpoint_candidates,
        skeleton_chains=skeleton.chains,
        foreground_polarity=polarity,
    )
