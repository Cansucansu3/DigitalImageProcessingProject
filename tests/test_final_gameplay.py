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


@pytest.mark.parametrize(("difficulty", "name", "limit", "cost", "allowance"), [
    ("easy", "Easy", 90, 10, 5),
    ("mid", "Medium", 60, 20, 4),
    ("hard", "Hard", 45, 30, 3),
])
def test_streamlit_difficulty_and_restart(difficulty, name, limit, cost, allowance):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    mode = app.button(key=f"home_{difficulty}")
    assert mode.label == f"{name} · {limit}s"
    mode.click().run()
    app.button(key="home_start").click().run()
    assert not app.exception
    assert app.button(key="arena_start_game").disabled
    app.radio[0].set_value("Choose a demonstration pair").run()
    assert not app.exception
    assert not app.button(key="arena_start_game").disabled
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Detected Difference Regions"] == "6"
    assert metrics["Found"] == "0 / 5"
    assert metrics["Time Left"] == f"{limit}s"
    assert metrics["Rank"] == name

    app.button(key="arena_start_game").click().run()
    hint = app.button(key="request_hint")
    assert f"Stage 1 (-{cost} pts)" in hint.label
    hint.click().run()
    assert app.session_state.hint_state.used == 1

    app.button(key="arena_start_game").click().run()
    assert not app.exception
    assert app.session_state.score == 0
    assert app.session_state.found_indices == set()
    assert app.session_state.hint_state.used == 0
    assert any(f"Hints remaining: {allowance}" in caption.value for caption in app.caption)

def test_sidebar_difficulty_switch_keeps_pair_and_processing_settings():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    app.button(key="home_start").click().run()
    app.radio[0].set_value("Choose a demonstration pair").run()
    pair = app.selectbox[0].value
    app.selectbox(key="processing_kernel").set_value(5).run()
    app.number_input(key="processing_area").set_value(45).run()
    regions = next(metric.value for metric in app.metric if metric.label == "Detected Difference Regions")

    for index, name, limit in ((2, "Hard", 45), (0, "Easy", 90), (1, "Medium", 60)):
        app.button(key=f"game_rank_{index}").click().run()
        assert not app.exception
        assert not app.get("dialog")
        assert app.button(key=f"game_rank_{index}").proto.type == "primary"
        assert app.selectbox[0].value == pair
        assert app.selectbox(key="processing_kernel").value == 5
        assert app.number_input(key="processing_area").value == 45
        metrics = {metric.label: metric.value for metric in app.metric}
        assert metrics["Rank"] == name
        assert metrics["Time Left"] == f"{limit}s"
        assert metrics["Detected Difference Regions"] == regions


@pytest.mark.parametrize("kwargs", [
    {"close_kernel_size": 4}, {"min_fragment_area": 0},
    {"min_fragment_area": 1.5}, {"min_fragment_area": True},
])
def test_advanced_processing_rejects_invalid_values(kwargs):
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        gameplay.detect_game_pair(image, image, **kwargs)


def test_advanced_parameters_change_regions_but_not_r166():
    raw = ROOT / "data/pairs/06-dollhouse"
    a, b = (cv2.imread(str(raw / f"image_{side}.png")) for side in ("a", "b"))
    default = gameplay.detect_game_pair(a, b)
    explicit = gameplay.detect_game_pair(a, b, close_kernel_size=11, min_fragment_area=30)
    assert default["boxes"] == explicit["boxes"]
    assert np.array_equal(default["grouped_mask"], explicit["grouped_mask"])
    for options, count in (({"close_kernel_size": 5}, 13), ({"min_fragment_area": 60}, 11)):
        changed = gameplay.detect_game_pair(a, b, **options)
        assert len(changed["boxes"]) == count
        assert not np.array_equal(changed["grouped_mask"], default["grouped_mask"])
        assert np.array_equal(changed["binary_mask"], default["binary_mask"])
        assert np.array_equal(changed["difference_map"], default["difference_map"])


def test_processing_controls_regenerate_preview_reset_and_lock():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    app.button(key="home_start").click().run()
    app.radio[0].set_value("Choose a demonstration pair").run()
    kernel = lambda: app.selectbox(key="processing_kernel")
    area = lambda: app.number_input(key="processing_area")
    signature = lambda: app.session_state["round_signature"][-2:]
    assert signature() == (11, 30)
    assert kernel().options == [f"{n} \u00d7 {n}" for n in range(1, 22, 2)]
    kernel().select(5).run()
    assert signature() == (5, 30)
    area().set_value(60).run()
    assert signature() == (5, 60)
    app.button(key="reset_processing").click().run()
    assert signature() == (11, 30)
    assert kernel().value == 11 and area().value == 30
    app.button(key="arena_start_game").click().run()
    assert kernel().disabled and area().disabled
    assert app.button(key="reset_processing").disabled
    reveal = next(button for button in app.button if "Reveal Answers" in button.label)
    reveal.click().run()
    assert not kernel().disabled and not area().disabled
    assert not app.exception
