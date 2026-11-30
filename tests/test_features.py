import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from difference_detection import DifferenceConfig, detect_differences
from difference_detection.features.gradient import gradient_difference
from difference_detection.features.lab import lab_difference
from difference_detection.features.local_normalized import local_difference
from difference_detection.features.ssim import combine_scales, ssim_difference
from difference_detection.normalization import normalize


def test_lab_black_white_is_one_hundred_lightness_units():
    black = np.zeros((1, 1, 3), dtype=np.uint8)
    white = np.full_like(black, 255)
    assert_allclose(lab_difference(black, white, (1, 0, 0)), [[100]], atol=0.01)


def test_equal_grayscale_colors_retain_chromatic_evidence():
    a = np.array([[[0, 0, 100], [0, 0, 0], [0, 0, 0]]], dtype=np.uint8)
    b = np.array([[[0, 51, 0], [0, 0, 0], [0, 0, 0]]], dtype=np.uint8)
    config = DifferenceConfig()
    result = detect_differences(a, b, config)
    assert result.feature_maps["lab"][0, 0] > 0.9
    assert result.binary_mask[0, 0] == 255


def test_ssim_preserves_negative_similarity_as_strong_dissimilarity():
    a = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    np.testing.assert_array_equal(ssim_difference(a, a, 15), 0)
    assert np.all(ssim_difference(a, 1 - a, 3) > 0.9)


def test_ssim_combination_uses_coarse_evidence_without_expanding_support():
    fine = np.array([[0, 0.2, 0.3]], np.float32)
    coarse = np.array([[0.7, 0.8, 0.1]], np.float32)
    assert_allclose(combine_scales({3: fine, 15: coarse}, (0.75, 0.25)),
                    [[0, 0.25, 0.25]])


def test_gradient_direction_and_constant_offset():
    a = np.tile(np.array([0, 0, 0.5, 0.5], np.float32), (3, 1))
    assert_array_equal(gradient_difference(a, a + 0.25, 0, 0), 0)
    assert np.max(gradient_difference(a, 0.5 - a, 0, 0)) == 1


def test_gradient_tolerance_discounts_adjacent_matching_vectors():
    a = np.array([[0, 0, 0.5, 0.5, 0.5, 0.5]], np.float32)
    b = np.array([[0, 0, 0, 0.5, 0.5, 0.5]], np.float32)
    strict = gradient_difference(a, b, 0, 0.65)
    tolerant = gradient_difference(a, b, 1, 0.65)
    assert np.all(tolerant <= strict)
    assert 0 < tolerant.max() < strict.max()


def test_local_difference_suppresses_constant_offsets_in_flat_regions():
    a = np.full((2, 3), 0.25, np.float32)
    assert_allclose(local_difference(a, a + 0.5, 15, 0.035), 0, atol=1e-6)


def test_normalization_clips_and_preserves_absolute_calibration():
    values = np.array([[-1, 0.1, 0.3, 0.5, 0.7]], np.float32)
    normalized = normalize(values, 0.1, 0.5)
    assert normalized.dtype == np.float32
    assert_allclose(normalized, [[0, 0, 0.5, 1, 1]], atol=1e-6)


