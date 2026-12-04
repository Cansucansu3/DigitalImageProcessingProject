from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from evaluation.annotation_data import dataset
from evaluation.phase2 import run_method
from evaluation.simple_detection import PAIRS
from integration import gameplay
from region_processing import extract_regions

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", PAIRS)
def test_production_pipeline_preserves_published_v3_and_runs_region_processing(name):
    control = name.endswith("-identical")
    raw = ROOT / "data/pairs" / ("01-bird" if control else name)
    a = cv2.imread(str(raw / "image_a.png"))
    b = a.copy() if control else cv2.imread(str(raw / "image_b.png"))
    result = gameplay.detect_game_pair(a, b)
    handoff = ROOT / "outputs/sumeyra_handoff_v3" / name
    published = cv2.imread(str(handoff / "binary_mask.png"), cv2.IMREAD_UNCHANGED)
    overlap = cv2.imread(str(handoff / "valid_overlap.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(result["binary_mask"], published)
    assert np.array_equal(result["valid_overlap"], overlap == 255)
    assert result["binary_mask"].dtype == np.uint8
    assert set(np.unique(result["binary_mask"])) <= {0, 255}
    assert result["image_a"].shape == result["image_b"].shape == a.shape
    assert not result["grouped_mask"][~result["valid_overlap"]].any()
    regions = extract_regions(result["binary_mask"], result["valid_overlap"])
    assert result["boxes"] == regions["boxes"]
    assert np.array_equal(result["grouped_mask"], regions["cleaned_mask"])
    if control:
        assert not result["boxes"] and not published.any()


def test_saved_independent_sample_replays_live_mask(tmp_path):
    source = ROOT / "data/pairs/01-bird"
    raw_a, raw_b = [(source / f"image_{side}.png").read_bytes() for side in "ab"]
    live = gameplay.detect_game_pair(gameplay.decode_png(raw_a), gameplay.decode_png(raw_b))
    root = tmp_path / "data/independent_test/pairs"
    saved = gameplay.save_independent_pair(root, "audit-bird", raw_a, raw_b)
    assert (saved / "image_a.png").read_bytes() == raw_a
    assert (saved / "image_b.png").read_bytes() == raw_b
    case, = dataset("independent", tmp_path)
    a, b = case.images()
    valid = case.valid_mask(a.shape[:2])
    assert np.array_equal(b, live["image_b"])
    assert np.array_equal(valid, live["valid_overlap"])
    replay, _ = run_method(a, b, "v3", valid)
    assert np.array_equal(replay, live["binary_mask"])
    with pytest.raises(FileExistsError):
        gameplay.save_independent_pair(root, "audit-bird", raw_a, raw_b)
    (saved / "image_b.png").write_bytes(raw_a)
    with pytest.raises(ValueError, match="differs from the preprocessing input"):
        dataset("independent", tmp_path)


def test_bad_uploads_are_rejected():
    with pytest.raises(ValueError, match="PNG files"):
        gameplay.decode_png(b"incorrect")
    with pytest.raises(ValueError, match="could not be decoded"):
        gameplay.decode_png(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError, match="Incompatible image aspect ratios"):
        gameplay.detect_game_pair(np.zeros((20, 20, 3), np.uint8),
                                  np.zeros((21, 20, 3), np.uint8))


@pytest.mark.parametrize("difficulty", ["easy", "mid", "hard"])
def test_streamlit_uses_same_live_targets_at_each_difficulty(difficulty):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    app.button(key=f"home_{difficulty}").click().run()
    app.button(key="home_start").click().run()
    assert not app.exception
    assert app.button(key="arena_start_game").disabled
    app.radio[0].set_value("Choose a demonstration pair").run()
    assert not app.exception
    assert not app.button(key="arena_start_game").disabled
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Detected Difference Regions"] == "6"
    assert metrics["Found"] == "0 / 5"
