from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from difference_detection import DifferenceConfig
from difference_detection.config import FEATURES
from difference_detection.fusion import fuse


@pytest.mark.parametrize(("method", "expected"), [("mean", 0.35), ("max", 0.8), ("hybrid", 0.62)])
def test_fusion_uses_active_features(method, expected):
    values = {name: np.array([[value]], np.float32)
              for name, value in zip(FEATURES, (0.8, 0.2, 1, 1))}
    config = replace(DifferenceConfig(), feature_weights=(1, 3, 0, 0), fusion=method)
    assert_allclose(fuse(values, config), [[expected]], atol=1e-6)


@pytest.mark.parametrize("kwargs", [
    {"feature_weights": (0, 0, 0, 0)}, {"ssim_windows": (3, 3, 15)},
    {"threshold_window": 4}, {"local_std_floor": 0}, {"gradient_tolerance": -1},
    {"feature_scales": (0.5, 1, 1, 1)}, {"mad_multiplier": float("nan")},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DifferenceConfig(**kwargs)

