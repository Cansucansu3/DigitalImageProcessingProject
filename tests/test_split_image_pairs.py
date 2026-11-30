import cv2
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tools.split_image_pairs import (
    Box, CropError, alignment_check, auto_boxes, prepare, read_source, validate_boxes,
)


def test_detects_both_orientations_and_excludes_gutter_and_frame():
    y, x = np.indices((48, 50))
    panel = np.pad(((3 * x**2 + 13 * y**2 + x * y) % 130 + 50).astype(np.uint8), 1)
    for axis in (0, 1):
        gutter = list(panel.shape)
        gutter[axis] = 7
        source = np.concatenate((panel, np.full(gutter, 255, np.uint8), panel), axis=axis)
        source = np.pad(source, 5, constant_values=255)
        a, b = auto_boxes(source)
        assert a == Box(6, 6, 56, 54)
        assert b == (Box(65, 6, 115, 54) if axis == 1 else Box(6, 63, 56, 111))
        assert_array_equal(a.extract(source), panel[1:-1, 1:-1])
        assert_array_equal(b.extract(source), panel[1:-1, 1:-1])


def test_rejects_flat_image_and_invalid_manual_crops():
    with pytest.raises(CropError, match="No unambiguous"):
        auto_boxes(np.full((84, 110), 255, np.uint8))
    with pytest.raises(CropError, match="sizes differ"):
        validate_boxes(Box(0, 0, 20, 20), Box(21, 0, 40, 20), (20, 40))
    with pytest.raises(CropError, match="overlap"):
        validate_boxes(Box(0, 0, 20, 20), Box(19, 0, 39, 20), (20, 40))
    with pytest.raises(CropError, match="outside"):
        validate_boxes(Box(0, 0, 20, 20), Box(20, 0, 40, 20), (20, 39))


def test_translation_warning_does_not_mutate_inputs():
    y, x = np.indices((96, 96))
    a = ((13 * y**2 + 3 * x**2 + x * y) % 230).astype(np.uint8)
    b = np.roll(a, shift=(3, -4), axis=(0, 1))
    originals = (a.copy(), b.copy())
    assert not alignment_check(a, a)[0]
    warnings, signals = alignment_check(a, b)
    assert any("Possible misalignment" in warning for warning in warnings)
    assert signals[0]["dx"] == pytest.approx(-4, abs=1)
    assert signals[0]["dy"] == pytest.approx(3, abs=1)
    assert_array_equal(a, originals[0])
    assert_array_equal(b, originals[1])


def test_manual_export_is_lossless_and_keeps_source(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    source = tmp_path / "source.png"
    image = np.arange(48, dtype=np.uint8).reshape(2, 8, 3)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    source.write_bytes(encoded.tobytes())
    target = tmp_path / "pairs" / "source"
    boxes = (Box(0, 0, 3, 2), Box(5, 0, 8, 2))
    prepare(source, target, boxes)
    assert_array_equal(read_source(target / "image_a.png"), boxes[0].extract(image))
    assert_array_equal(read_source(target / "image_b.png"), boxes[1].extract(image))
    assert source.read_bytes() == encoded.tobytes()
    assert (target / "preview.png").stat().st_size > 0
    with pytest.raises(CropError, match="already exists"):
        prepare(source, target, boxes)

