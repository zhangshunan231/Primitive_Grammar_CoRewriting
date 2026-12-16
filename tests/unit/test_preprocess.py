import numpy as np
import pytest
from scipy import ndimage

from keyfret.preprocess import PreprocessConfig, preprocess_image
from keyfret.preprocess.orientation import estimate_orthogonal_rotation
from keyfret.render import render_hard
from keyfret.synthetic import make_synthetic_program


def _synthetic_image(size: int = 192) -> np.ndarray:
    return np.asarray(
        render_hard(make_synthetic_program(), width=size, height=size, supersampling=2),
        dtype=np.float32,
    ) / 255.0


def test_dark_and_light_foreground_polarity_are_detected():
    dark = preprocess_image(_synthetic_image(), config=PreprocessConfig(assume_rectified=True))
    light = preprocess_image(1.0 - _synthetic_image(), config=PreprocessConfig(assume_rectified=True))
    assert dark.foreground_polarity == "dark"
    assert light.foreground_polarity == "light"
    assert dark.centerline_mask.sum() > 0
    assert light.centerline_mask.sum() > 0


def test_dominant_rotation_is_estimated_and_canonicalized():
    # scipy's positive display rotation is counter-clockwise, hence a negative
    # image-coordinate (clockwise-positive) estimate.
    rotated = ndimage.rotate(_synthetic_image(), 14.0, reshape=False, cval=1.0)
    features = preprocess_image(rotated)
    assert np.degrees(features.dominant_rotation_rad) == pytest.approx(-14.0, abs=1.5)
    assert abs(np.degrees(estimate_orthogonal_rotation(features.foreground))) < 1.5
    assert len(features.endpoints) == 8


def test_observation_contains_fixed_centerline_distance_features():
    features = preprocess_image(_synthetic_image(), config=PreprocessConfig(assume_rectified=True))
    assert features.centerline_points.shape[1] == 2
    assert features.centerline_distance.shape == features.image.shape
    assert np.all(features.centerline_distance >= 0)
    rows, columns = np.nonzero(features.centerline_mask)
    assert np.max(features.centerline_distance[rows, columns]) == 0


def test_small_foreground_is_adaptively_upsampled_without_cropping():
    image = np.ones((64, 64), dtype=np.float32)
    image[30:34, 10:54] = 0.0
    features = preprocess_image(
        image,
        config=PreprocessConfig(
            assume_rectified=True,
            max_size=128,
            adaptive_min_foreground_extent_px=32,
        ),
    )
    assert features.image.shape == (128, 128)
    assert features.foreground.shape == features.image.shape
    assert features.centerline_mask.sum() > 0


def test_optional_skeleton_cleanup_removes_border_connected_foreground():
    image = np.ones((96, 96), dtype=np.float32)
    image[:, 2:6] = 0.0
    image[40:56, 24:72] = 0.0
    features = preprocess_image(
        image,
        config=PreprocessConfig(
            foreground_polarity="dark",
            assume_rectified=True,
            clear_border_components=True,
        ),
    )
    assert not np.any(features.centerline_mask[:, :10])
    assert features.centerline_mask[40:56, 24:72].sum() > 0
