"""Regression coverage for the separate provisional R166 detector."""
import cv2
import numpy as np
import pytest

from difference_detection.image_io import read_image
from difference_detection.lab_v3 import R166, detect_lab_v3
from evaluation.annotation_data import dataset
from evaluation.phase2 import SimpleConfig, lab_scores, predict_lab
from evaluation.simple_detection import ROOT, otsu_cutoff


@pytest.mark.parametrize("case", dataset("development"), ids=lambda case: case.name)
def test_r166_matches_the_reviewed_evaluation_path(case):
    a, b = case.images()
    valid = case.valid_mask(a.shape[:2])
    result = detect_lab_v3(a, b, valid_overlap=valid.astype(np.uint8)*255)
    config = SimpleConfig(3, .5, 1.15, 16.25)
    scores = lab_scores(a, b, config.radius, config.lightness, valid)
    otsu, _ = otsu_cutoff(scores[valid], 0.)
    np.testing.assert_array_equal(result.difference_map, scores)
    np.testing.assert_array_equal(result.binary_mask, predict_lab(scores, otsu, config, valid))
    assert result.final_threshold == max(16.25, 1.15 * otsu)
    assert not result.binary_mask[~valid].any() and not result.difference_map[~valid].any()
    assert (not result.binary_mask.any()) == case.control


def test_v3_requires_valid_overlap_and_keeps_invalid_pixels_out_of_matching():
    a = np.zeros((1, 6, 3), np.uint8)
    b = a.copy()
    b[0, 0] = (0, 0, 255)
    valid = np.array([[True, False, False, False, True, True]])
    a[0, 1] = (0, 0, 255)
    result = detect_lab_v3(a, b, valid_overlap=valid)
    assert result.binary_mask.tolist() == [[255, 0, 0, 0, 0, 0]]
    a[0, 1] = (255, 170, 0)
    np.testing.assert_array_equal(detect_lab_v3(a, b, valid_overlap=valid).difference_map,
                                  result.difference_map)
    with pytest.raises(ValueError, match="no valid pixels"):
        detect_lab_v3(a, b, valid_overlap=np.zeros_like(valid))
    with pytest.raises(ValueError, match="valid_overlap"):
        detect_lab_v3(a, b, valid_overlap=np.ones_like(valid, dtype=np.float32))
    assert (R166.a_weight, R166.b_weight) == (1., 1.)
