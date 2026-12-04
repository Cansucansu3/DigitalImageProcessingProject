"""Regression tests for interaction geometry and preservation of scientific results."""

from pathlib import Path

import cv2
import pytest

from evaluation.simple_detection import PAIRS
from integration.game_interaction import PanelClick, feedback_markers, hit_region, score_click
from integration.gameplay import detect_game_pair
from region_processing.evaluate_v3 import box_metrics, load_pair, rates

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (800, 600, 3)
BOXES = [(100, 200, 2, 2), (350, 400, 20, 20)]


def event(side, x, y, width=480, height=640):
    return {"side": side, "x": x * width / SHAPE[1], "y": y * height / SHAPE[0],
            "width": width, "height": height}


def play(click, found, score):
    return score_click(click, SHAPE, BOXES, found, score, hit_points=100, miss_penalty=15)


@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("width,height", [(660, 880), (300, 400), (183.5, 244.67)])
def test_both_registered_panels_map_using_measured_dimensions(side, width, height):
    click = event(side, 101, 201, width, height)
    assert PanelClick.from_event(click).canonical(SHAPE) == pytest.approx((101, 201))
    assert play(click, set(), 0) == ({0}, 100, "found")


@pytest.mark.parametrize("first,second", [("a", "b"), ("b", "a")])
def test_cross_panel_clicks_share_ids_and_do_not_score_twice(first, second):
    found, score, _ = play(event(first, 101, 201), set(), 0)
    assert play(event(second, 101, 201), found, score) == ({0}, 100, "duplicate")
    assert play(event(second, 355, 405), found, score) == ({0, 1}, 200, "found")


@pytest.mark.parametrize("side", ["a", "b"])
def test_invalid_and_wrong_clicks_are_distinct(side):
    assert play(event(side, 500, 700), {0}, 100) == ({0}, 85, "miss")
    assert play(event(side, 500, 700), {0}, 1) == ({0}, 0, "miss")
    assert play(event(side, -1, 0), {0}, 100) == ({0}, 100, "ignored")


@pytest.mark.parametrize("width,height", [(720, 960), (180, 240)])
def test_minimum_hitbox_is_in_css_pixels(width, height):
    near = event("a", 101, 201, width, height)
    near["x"] += 13
    assert hit_region(near, SHAPE, BOXES) == 0
    near["x"] += 11
    assert hit_region(near, SHAPE, BOXES) is None


def test_overlapping_hitboxes_prefer_nearest_then_stable_id():
    boxes = [(100, 200, 2, 2), (120, 200, 2, 2)]
    assert hit_region(event("a", 109, 201), SHAPE, boxes) == 0
    assert hit_region(event("b", 113, 201), SHAPE, boxes) == 1
    assert hit_region(event("a", 111, 201), SHAPE, boxes) == 0


def test_feedback_hides_undiscovered_regions_until_reveal():
    found = feedback_markers(BOXES, {1}, False, SHAPE)
    assert [(marker["id"], marker["kind"]) for marker in found] == [(1, "found")]
    revealed = feedback_markers(BOXES, {1}, True, SHAPE)
    assert [(marker["id"], marker["kind"]) for marker in revealed] == [(0, "missed"), (1, "found")]
    assert BOXES == [(100, 200, 2, 2), (350, 400, 20, 20)]


def test_production_region_metrics_are_unchanged():
    tp = fp = fn = 0
    for name in PAIRS:
        if name.endswith("-identical"):
            continue
        raw = ROOT / "data/pairs" / name
        a, b = (cv2.imread(str(raw / f"image_{side}.png")) for side in "ab")
        result = detect_game_pair(a, b)
        _, _, truth, _ = load_pair(ROOT / "outputs/sumeyra_handoff_v3" / name)
        measured = box_metrics(result["boxes"], truth)
        tp += measured["tp"]
        fp += measured["fp_unmatched"] + measured["fp_duplicates"]
        fn += measured["fn"]
    assert (tp, fp, fn) == (42, 6, 3)
    assert round(rates(tp, fp, fn)[2], 3) == 0.903
