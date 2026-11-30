from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from difference_detection import DifferenceConfig
from difference_detection.thresholding import apply_threshold


@pytest.mark.parametrize("method", ["otsu", "mad", "local", "hysteresis"])
@pytest.mark.parametrize("value", [0, 0.01, 0.8, 1])
def test_flat_distribution_abstains(method, value):
    config = replace(DifferenceConfig(), threshold_method=method)
    final, strong, weak, thresholds = apply_threshold(np.full((2, 3), value, np.float32), config)
    assert not final.any() and not strong.any()
    # An above-floor flat map can contain weak evidence but no seeds.
    assert np.all((weak == 0) | (weak == 255))
    assert np.all(np.isfinite(thresholds["high"]))


@pytest.mark.parametrize(("connectivity", "diagonal"), [(4, 0), (8, 255)])
def test_hysteresis_preserves_connected_weak_evidence(connectivity, diagonal):
    values = np.array([[0.9, 0.18, 0, 0.18], [0, 0, 0.18, 0], [0, 0, 0, 0]], np.float32)
    config = replace(DifferenceConfig(), connectivity=connectivity)
    final, strong, weak, thresholds = apply_threshold(values, config)
    assert_array_equal(strong, [[255, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    assert_array_equal(weak, [[255, 255, 0, 255], [0, 0, 255, 0], [0, 0, 0, 0]])
    assert_array_equal(final, [[255, 255, 0, diagonal], [0, 0, diagonal, 0], [0, 0, 0, 0]])
    assert thresholds["high"] == pytest.approx(0.23)


def test_local_threshold_is_spatial_and_bounded():
    values = np.array([[0, 0, 0, 0.4, 0.7], [0, 0, 0, 0.4, 0.9]], np.float32)
    config = replace(DifferenceConfig(), threshold_method="local", threshold_window=3)
    final, _, _, thresholds = apply_threshold(values, config)
    high = thresholds["high"]
    assert high.shape == values.shape
    assert np.ptp(high) > 0
    assert float(high.max()) <= config.minimum_threshold + config.local_max_increase + 1e-6
    assert final[1, -1] == 255



def test_mad_raises_cutoff_on_nonzero_background_spread():
    values = np.array([[0.05, 0.1, 0.15, 0.2, 0.9]], np.float32)
    config = replace(DifferenceConfig(), threshold_method="mad")
    final, _, _, thresholds = apply_threshold(values, config)
    assert thresholds["high"] == pytest.approx(0.15 + 4.5 * 1.4826 * 0.05)
    assert_array_equal(final, [[0, 0, 0, 0, 255]])


@pytest.mark.parametrize(("method", "basis"), [("mad", "mad"), ("hysteresis", "mad"),
                                            ("hysteresis", "local")])
def test_saturated_mad_recovers_only_the_upper_tail(method, basis):
    values = np.linspace(0.02, 1.0, 100, dtype=np.float32).reshape(10, 10)
    config = replace(DifferenceConfig(), threshold_method=method, hysteresis_basis=basis)
    final, strong, weak, thresholds = apply_threshold(values, config)
    assert thresholds["raw_high"] > 1.0
    assert thresholds["strategy"] == "upper_tail"
    assert 0 < np.count_nonzero(strong) <= 5
    assert np.count_nonzero(strong) <= np.count_nonzero(final) <= np.count_nonzero(weak) <= 10
    assert np.all(np.asarray(thresholds["low"]) <= np.asarray(thresholds["high"]))


def test_saturated_plateau_does_not_force_strong_seeds():
    values = np.linspace(0.02, 0.90, 100, dtype=np.float32).reshape(10, 10)
    values[-1] = 1.0
    final, strong, weak, thresholds = apply_threshold(values, DifferenceConfig())
    assert thresholds["raw_high"] > 1.0
    assert thresholds["high"] == 1
    assert not final.any() and not strong.any() and not weak.any()


def test_nuisance_only_below_absolute_floor_abstains():
    values = np.linspace(0, 0.20, 100, dtype=np.float32).reshape(10, 10)
    final, strong, _, thresholds = apply_threshold(values, DifferenceConfig())
    assert thresholds["strategy"] == "mad"
    assert not final.any() and not strong.any()
