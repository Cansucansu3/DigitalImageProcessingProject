import numpy as np
import pytest

from difference_detection.lab_v1 import detect_lab_v1, symmetric_local_distance
from integration.pipeline import run_pair


def test_v1_identical_pair_has_empty_mask_and_zero_map():
    image = np.full((12, 14, 3), 80, np.uint8)
    result = detect_lab_v1(image, image.copy())
    assert result.binary_mask.dtype == np.uint8
    assert result.binary_mask.shape == image.shape[:2]
    assert set(np.unique(result.binary_mask)) <= {0, 255}
    assert not result.binary_mask.any()
    assert not result.difference_map.any()
    assert result.final_threshold == 10.0


def test_local_matching_detects_color_change_and_respects_invalid_overlap():
    a = np.zeros((20, 20, 3), np.uint8)
    b = a.copy()
    b[8:12, 8:12] = (0, 0, 255)
    valid = np.ones((20, 20), np.uint8)
    valid[:4] = 0
    result = detect_lab_v1(a, b, valid_overlap=valid)
    assert not result.binary_mask[:4].any()
    assert result.binary_mask[8:12, 8:12].any()


def test_rejects_mismatched_images_without_resizing():
    with pytest.raises(ValueError, match="identical dimensions"):
        run_pair(np.zeros((10, 12, 3), np.uint8), np.zeros((11, 12, 3), np.uint8))


def test_pipeline_preserves_bgr_uint8_and_identical_control():
    a = np.random.default_rng(3).integers(0, 256, (80, 90, 3), dtype=np.uint8)
    run = run_pair(a, a.copy())
    assert run["image_a"].shape == run["image_b"].shape == a.shape
    assert run["image_a"].dtype == run["image_b"].dtype == np.uint8
    assert run["result"].binary_mask.shape == a.shape[:2]
    assert not run["result"].binary_mask.any()


def test_symmetric_local_distance_shape_and_finite_values():
    a = np.zeros((4, 5, 3), np.float32)
    b = a.copy()
    b[1, 2] = 3
    distance = symmetric_local_distance(a, b)
    assert distance.shape == (4, 5)
    assert np.isfinite(distance).all()
