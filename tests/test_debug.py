import json

import numpy as np
from numpy.testing import assert_array_equal

from difference_detection import DifferenceConfig, detect_differences
from difference_detection.baselines import baseline_detections
from difference_detection.image_io import read_image
from difference_detection.visualization import save_debug


def test_baselines_and_debug_output_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    a = np.full((2, 2, 3), 90, np.uint8)
    baselines = baseline_detections(a, a)
    assert set(baselines) == {"absolute_fixed", "absolute_otsu", "single_ssim"}
    for mask, runtime in baselines.values():
        assert mask.dtype == np.uint8 and mask.shape == (2, 2)
        assert not mask.any() and runtime >= 0
    result = detect_differences(a, a, DifferenceConfig(hysteresis_basis="local"))
    save_debug(a, a, result, tmp_path,
               baseline_masks={key: mask for key, (mask, _) in baselines.items()})
    assert (tmp_path / "debug.png").stat().st_size > 0
    assert_array_equal(read_image(tmp_path / "binary_mask.png", 0), result.binary_mask)
    assert_array_equal(np.load(tmp_path / "combined.npy"), result.combined_map)
    assert_array_equal(np.load(tmp_path / "threshold_high.npy"), result.thresholds["high"])
    report = json.loads((tmp_path / "diagnostics.json").read_text(encoding="utf-8"))
    assert report["thresholds"]["high"]["max"] == np.float32(0.23)

