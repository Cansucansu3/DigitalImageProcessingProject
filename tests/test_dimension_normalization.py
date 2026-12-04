"""Game dimension normalization, detector parity, and reference geometry."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from evaluation.annotation_data import dataset
from evaluation.phase2 import run_method
from integration.dimension_normalization import normalize_dimensions
from integration.game_interaction import PanelClick, score_click
from integration.game_targets import gameplay_target_ids
from integration.gameplay import detect_game_pair, save_independent_pair
from integration.hint_system import extract_hint_features

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reference():
    source = cv2.imread(str(ROOT / "data/pairs/09-underwater/image_a.png"))
    image = cv2.resize(source, (710, 470), interpolation=cv2.INTER_AREA)
    cv2.line(image, (50, 310), (655, 391), (255, 255, 255), 1)
    return image


def resized(image, size):
    interpolation = cv2.INTER_AREA if size[0] < image.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


@pytest.mark.parametrize("size", [(707, 471), (355, 235), (1420, 940), (717, 464)])
def test_identical_content_with_sampling_and_thin_detail(reference, size):
    result = detect_game_pair(reference, resized(reference, size))
    assert result["image_a"].shape == result["image_b"].shape == reference.shape
    assert np.array_equal(result["image_a"], reference)
    assert not result["binary_mask"].any()
    assert not result["boxes"]
    assert result["valid_overlap"].mean() > .95


def test_padding_is_excluded_and_transforms_are_composed(reference):
    moving = resized(reference, (707, 471))
    norm = normalize_dimensions(moving, reference.shape)
    assert norm.resized_size == (705, 470)
    assert norm.content_origin == (2, 0)
    assert not np.any(norm.support[:, :2])
    assert not np.any(norm.support[:, -3:])
    assert np.all(norm.support[:, 2:-3])
    result = detect_game_pair(reference, moving)
    valid = result["valid_overlap"]
    metadata = result["dimension_normalization"]
    registration = np.asarray(metadata["canvas_to_reference"])
    padded_support = cv2.warpPerspective(norm.support, registration, (710, 470))
    assert np.any(~valid)
    assert not np.any(valid[padded_support < 1 - 1e-6])
    assert not np.any(result["binary_mask"][~valid])
    forward = result["moving_to_reference"]
    assert forward == pytest.approx(registration @ norm.raw_to_canvas)
    assert result["reference_to_moving"] @ forward == pytest.approx(np.eye(3), abs=1e-9)
    # Check actual pixel-center mapping into the unwarped content rectangle.
    origin = norm.raw_to_canvas @ np.array([0., 0., 1.])
    assert origin[0] == pytest.approx(2 + (705 / 707 - 1) / 2)


def test_incompatible_aspect_ratio_is_rejected_before_registration(reference):
    with pytest.raises(ValueError, match=r"Incompatible image aspect ratios.*maximum 3%"):
        detect_game_pair(reference, resized(reference, (470, 710)))


def test_valid_difference_and_thin_added_detail_are_preserved(reference):
    changed = reference.copy()
    cv2.circle(changed, (475, 150), 18, (0, 0, 255), -1)
    cv2.line(changed, (260, 34), (321, 34), (0, 0, 255), 1)
    result = detect_game_pair(reference, resized(changed, (707, 471)))
    assert result["binary_mask"][145:156, 470:481].any()
    assert np.count_nonzero(result["binary_mask"][32:37, 260:321]) >= 25
    assert not result["binary_mask"][307:400, 50:656].any()
    boxes = result["boxes"]
    target_ids = gameplay_target_ids(result["image_a"], result["image_b"], result["binary_mask"], boxes)
    result["target_ids"] = target_ids
    assert len(extract_hint_features(result)) == len(set(target_ids))
    for side in ("a", "b"):
        click = {"x": 237.5, "y": 75, "width": 355, "height": 235, "side": side}
        assert PanelClick.from_event(click).canonical(reference.shape) == (475, 150)
        found, points, outcome = score_click(
            click, reference.shape, boxes, set(), 0, hit_points=100, miss_penalty=15,
            target_ids=target_ids,
        )
        assert outcome == "found" and len(found) == 1 and points == 100


def test_unequal_saved_pair_replays_same_mask(tmp_path, reference):
    edited = reference.copy()
    cv2.circle(edited, (475, 150), 18, (0, 0, 255), -1)
    moving = resized(edited, (707, 471))
    raw_a, raw_b = (cv2.imencode(".png", image)[1].tobytes() for image in (reference, moving))
    root = tmp_path / "data/independent_test/pairs"
    destination = save_independent_pair(root, "different-dimensions", raw_a, raw_b)
    assert (destination / "image_a.png").read_bytes() == raw_a
    assert (destination / "image_b.png").read_bytes() == raw_b
    metadata = json.loads((destination / "preprocessing.json").read_text(encoding="utf8"))
    assert metadata["dimension_normalization"]["original_b_size"] == [707, 471]
    case, = dataset("independent", tmp_path)
    a, b = case.images()
    mask, _ = run_method(a, b, "v3", case.valid_mask(a.shape[:2]))
    expected = detect_game_pair(reference, moving)
    assert np.array_equal(a, expected["analysis_a"])
    assert np.array_equal(mask, expected["binary_mask"])

def test_exact_normalized_equality_needs_no_reference_resampling(reference):
    moving = np.repeat(np.repeat(reference, 2, axis=0), 2, axis=1)
    result = detect_game_pair(reference, moving)
    assert result["alignment_method"] == "identical"
    assert np.array_equal(result["analysis_a"], reference)
    assert not result["binary_mask"].any()
