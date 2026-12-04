"""Regression tests for downstream visual evidence and hint state."""

import cv2
import numpy as np
import pytest

from integration.hint_system import (
    Change, HINT_POLICIES, HintState, classify, extract_hint_features,
    hint_message, next_hint, request_hint, spatial_location,
)


@pytest.mark.parametrize("row", range(3))
@pytest.mark.parametrize("col", range(3))
def test_spatial_grid_is_resolution_independent(row, col):
    names = (
        ("top-left area", "top-center area", "top-right area"),
        ("middle-left area", "center", "middle-right area"),
        ("bottom-left area", "bottom-center area", "bottom-right area"),
    )
    assert spatial_location([(col * 30 + 10, row * 30 + 10, 10, 10)], (90, 90)) == names[row][col]
    assert spatial_location([(col * 60 + 20, row * 60 + 20, 20, 20)], (180, 180)) == names[row][col]


def solid(lab):
    return cv2.cvtColor(np.full((100, 100, 3), lab, np.float32), cv2.COLOR_LAB2BGR)


def fixture(a, b, boxes=None, targets=None, valid=None):
    a, b = [np.rint(im * 255).astype(np.uint8) for im in (a, b)]
    if boxes is None:
        boxes = [(10, 10, 60, 60)]
    return {
        "image_a": a, "image_b": b,
        "boxes": boxes, "target_ids": list(range(len(boxes))) if targets is None else targets,
        "valid_overlap": np.ones(a.shape[:2], dtype=bool) if valid is None else valid,
        "binary_mask": np.any(a != b, axis=2).astype(np.uint8) * 255,
    }


@pytest.mark.parametrize("color,expected", [
    ((55, 35, -22), Change.COLOR_CHANGE),
    ((75, 0, 0), Change.BRIGHTNESS_CHANGE),
    ((33, 28, 0), Change.GENERAL_DIFFERENCE),
    ((59, 2, 0), Change.GENERAL_DIFFERENCE),
])
def test_synthetic_color_lightness_and_ambiguous_features(color, expected):
    feature = extract_hint_features(fixture(solid((55, 0, 0)), solid(color)))[0]
    assert feature.change == expected
    assert feature.evidence.pixels == 3600
    assert feature.relative_area == pytest.approx(.36)
    assert feature.evidence.edge_mismatch == 0
    if expected == Change.COLOR_CHANGE:
        assert feature.evidence.chroma > 35 and feature.evidence.lightness < 1
    if expected == Change.BRIGHTNESS_CHANGE:
        assert feature.evidence.signed_lightness > 18 and feature.evidence.direction_agreement == 1
        assert "brighter in Image B" in hint_message(feature, 2)


def test_structure_vs_one_pixel_edge_residual():
    a = solid((55, 0, 0))
    b = a.copy()
    a[18:50, 24:40] = 0
    b[18:34, 40:68] = 0
    shape = extract_hint_features(fixture(a, b))[0]
    assert shape.change == Change.STRUCTURAL_CHANGE and shape.evidence.edge_mismatch >= .48
    shifted = solid((55, 0, 0))
    shifted[18:50, 25:41] = 0
    residual = extract_hint_features(fixture(a, shifted))[0]
    assert residual.evidence.edge_mismatch <= .32


def test_group_support_excludes_gaps_overlap_and_invalid_pixels():
    valid = np.ones((100, 100), bool)
    valid[:2] = False
    boxes = [(0, 0, 5, 5), (1, 0, 5, 5), (95, 90, 5, 5)]
    result = fixture(solid((40, 0, 0)), solid((75, 0, 0)), boxes, [0, 0, 0], valid)
    original = result["binary_mask"].copy()
    feature = extract_hint_features(result)[0]
    assert feature.location == "multiple areas of the images"
    assert feature.change == Change.BRIGHTNESS_CHANGE
    assert feature.evidence.pixels == (6 * 3 + 5 * 5)
    assert feature.size == "small"
    assert feature.outlines[0][:2] == (0, 0)
    assert sum(feature.outlines[-1][::2]) == pytest.approx(1)
    assert np.array_equal(original, result["binary_mask"])


def test_tiny_and_invalid_support_are_conservative_and_control_empty():
    valid = np.ones((100, 100), bool)
    valid[:5] = False
    result = fixture(solid((55, 0, 0)), solid((80, 0, 0)),
                     [(0, 0, 3, 3), (0, 5, 3, 3)], valid=valid)
    features = extract_hint_features(result)
    assert [feature.evidence.pixels for feature in features.values()] == [0, 9]
    assert all(feature.change == Change.GENERAL_DIFFERENCE for feature in features.values())
    assert features[1].size == "very small"
    assert classify(features[1].evidence, displacement=True) == Change.GENERAL_DIFFERENCE
    assert extract_hint_features(fixture(solid((55, 0, 0)), solid((55, 0, 0)), [])) == {}


@pytest.fixture
def features():
    return extract_hint_features(fixture(solid((55, 0, 0)), solid((55, 35, -22)),
                                         [(4, 4, 20, 20), (70, 70, 20, 20)]))


@pytest.mark.parametrize("level", HINT_POLICIES)
def test_stages_costs_caps_and_no_repeat(level, features):
    policy = HINT_POLICIES[level]
    state, score = HintState(), 200
    for expected, price in enumerate(policy.costs, 1):
        next_before = next_hint(state, policy, features, set(), True)
        assert next_before[:2] == (0, expected)
        old = score
        state, score, text = request_hint(state, policy, features, set(), True, score)
        assert state.stage(0) == expected and score == old - price
        assert next_hint(state, policy, features, set(), True) == next_hint(
            state, policy, features, set(), True
        )
        assert ("color change" in text) == (expected > 1)
    assert request_hint(state, policy, features, set(), True, score)[:2] == (state, score)
    while state.used < policy.allowance:
        state, score, _ = request_hint(state, policy, features, {0}, True, score)
    assert request_hint(state, policy, features, {0}, True, score)[:2] == (state, score)


def test_discovery_move_reset_round_end_and_score_floor(features):
    policy = HINT_POLICIES["hard"]
    initial = HintState()
    state, score, _ = request_hint(initial, policy, features, set(), True, 2)
    assert score == 0
    assert next_hint(state, policy, features, {0}, True)[:2] == (1, 1)
    assert next_hint(state, policy, features, set(), True, move=True)[:2] == (1, 1)
    assert next_hint(HintState(), policy, features, set(), True)[:2] == (0, 1)
    assert request_hint(state, policy, features, {0, 1}, True, score)[:2] == (state, score)
    assert request_hint(state, policy, features, set(), False, score)[:2] == (state, score)


def test_mixed_lightness_directions_use_general_fallback():
    a = solid((55, 0, 0))
    b = solid((75, 0, 0))
    b[:, :50] = solid((35, 0, 0))[:, :50]
    feature = extract_hint_features(fixture(a, b, [(20, 20, 60, 60)]))[0]
    assert feature.evidence.direction_agreement == pytest.approx(.5)
    assert feature.change != Change.BRIGHTNESS_CHANGE


def test_invalid_border_cannot_create_structural_hint():
    a, b = solid((55, 0, 0)), solid((75, 0, 0))
    b[:, :5] = 0
    valid = np.ones((100, 100), bool)
    valid[:, :5] = False
    feature = extract_hint_features(fixture(a, b, [(4, 10, 14, 40)], valid=valid))[0]
    assert feature.evidence.pixels == 13 * 40
    assert feature.evidence.edge_pixels == 0
    assert feature.change == Change.BRIGHTNESS_CHANGE


def test_correspondence_pair_has_one_position_hint_with_two_outlines():
    boxes = [(8, 14, 10, 10), (75, 14, 10, 10)]
    feature = extract_hint_features(fixture(solid((40, 0, 0)), solid((75, 0, 0)), boxes, [0, 0]))[0]
    assert feature.change == Change.POSITION_CHANGE
    assert feature.location == "top band"
    assert len(feature.outlines) == 2
    assert "may have changed its position" in hint_message(feature, 2)
