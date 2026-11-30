from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from difference_detection import DifferenceConfig, DifferenceResult, detect_differences


@pytest.mark.parametrize("method", ["otsu", "mad", "local", "hysteresis"])
def test_identical_is_zero(method):
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    result = detect_differences(image, image.copy(), DifferenceConfig(threshold_method=method))
    for output in (result.binary_mask, result.strong_mask, result.weak_mask,
                   result.combined_map, *result.feature_maps.values(), *result.ssim_maps.values()):
        assert not output.any()


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (2, 3), (17, 19)])
def test_nonidentical_uniform_pair_output_contract(shape):
    a = np.full((*shape, 3), 70, dtype=np.uint8)
    b = np.full_like(a, 150)
    result = detect_differences(a, b, DifferenceConfig(
        gradient_tolerance=1, hysteresis_basis="local"))
    assert isinstance(result, DifferenceResult)
    assert tuple(result.feature_maps) == ("lab", "ssim", "gradient", "local_normalized")
    assert tuple(result.ssim_maps) == (3, 7, 15)
    for feature in (result.combined_map, *result.feature_maps.values(), *result.ssim_maps.values()):
        assert feature.shape == shape
        assert feature.dtype == np.float32
        assert np.isfinite(feature).all()
        assert ((0 <= feature) & (feature <= 1)).all()
    for mask in (result.binary_mask, result.strong_mask, result.weak_mask):
        assert mask.shape == shape
        assert mask.dtype == np.uint8
        assert set(np.unique(mask)) <= {0, 255}
    assert result.thresholds["high"].shape == shape


@pytest.mark.parametrize(("bad", "error"), [
    (None, TypeError), (np.zeros((2, 3, 3)), TypeError),
    (np.zeros((2, 3), np.uint8), ValueError), (np.zeros((0, 3, 3), np.uint8), ValueError),
    (np.zeros((3, 3, 3), np.uint8), ValueError),
])
def test_invalid_inputs(bad, error):
    valid = np.zeros((2, 3, 3), np.uint8)
    with pytest.raises(error, match="image_a|image_b"):
        detect_differences(valid, bad)


def test_noncontiguous_inputs_are_reproducible_and_unmodified():
    a = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)[:, ::-1]
    b = np.flip(a, axis=0)
    originals = [a.copy(), b.copy()]
    config = replace(DifferenceConfig(), hysteresis_basis="local")
    first, second = [detect_differences(a, b, config) for _ in range(2)]
    for item in ("combined_map", "strong_mask", "weak_mask", "binary_mask"):
        assert_array_equal(getattr(first, item), getattr(second, item))
    for name in first.feature_maps:
        assert_array_equal(first.feature_maps[name], second.feature_maps[name])
    assert_array_equal(first.thresholds["high"], second.thresholds["high"])
    assert_array_equal(a, originals[0])
    assert_array_equal(b, originals[1])


def test_one_code_value_uniform_difference_stays_below_noise_floor():
    a = np.full((3, 4, 3), 100, np.uint8)
    result = detect_differences(a, a + 1)
    assert not result.combined_map.any()
    assert not result.binary_mask.any()

