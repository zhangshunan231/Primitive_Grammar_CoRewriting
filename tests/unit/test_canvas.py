import numpy as np
import pytest

from keyfret.preprocess.canvas import normalize_crop
from keyfret.preprocess.grid import regularize_grid


def test_binary_crop_keeps_aspect_and_is_invariant_to_enlargement_and_polarity():
    mask = np.zeros((100, 360), dtype=np.uint8)
    mask[35:42, 10:340] = 255
    mask[35:80, 40:47] = 255
    enlarged = np.repeat(np.repeat(255 - mask, 4, 0), 4, 1)
    canvas, info = normalize_crop(enlarged)
    assert info.source_size == (1440, 400)
    assert info.content_box == (16, 146, 376, 246)
    assert info.binary and info.source_polarity == "dark"
    np.testing.assert_array_equal(canvas, normalize_crop(mask)[0])
    np.testing.assert_array_equal(canvas[146:246, 16:376], mask / 255)
    assert canvas.sum() == np.count_nonzero(mask)
    np.testing.assert_array_equal(canvas.T, normalize_crop(mask.T)[0])
    np.testing.assert_array_equal(canvas, normalize_crop(canvas)[0])


def test_photo_keeps_intermediate_levels_and_has_centered_padding():
    photo = np.ones((77, 241), np.float32)
    photo[20:35, 30:220] = np.linspace(0, 0.8, 190)
    canvas, info = normalize_crop(photo)
    x, y, right, bottom = info.content_box
    assert not info.binary and not info.grid_regularized
    assert right - x == 360
    assert bottom - y == round(77 * 360 / 241)
    assert abs(y - (info.canvas_size - bottom)) <= 1
    assert np.unique(canvas).size > 100
    assert np.all(canvas[:y] == canvas[0, 0])


def test_grid_preserves_a_missing_link_and_an_open_boundary():
    crop = np.zeros((60, 100), dtype=np.float32)
    for y in [10, 30, 50]:
        crop[y - 3 : y + 4, 7:94] = 1
    for x in [10, 30, 50, 70, 90]:
        crop[7:54, x - 3 : x + 4] = 1
    crop[27:34, 34:47] = 0
    crop[7:14, :7] = 1
    result = regularize_grid(crop)
    assert result[30, 40] == 0 and result[30, 60] == 1
    assert result[10, 0] == 1 and result[50, 0] == 0


def test_unusable_inputs_do_not_generate_an_invented_grid():
    with pytest.raises(ValueError, match="contrast"):
        normalize_crop(np.ones((32, 64)))
    with pytest.raises(ValueError, match="No regular grid"):
        normalize_crop(np.eye(64), grid=True)
