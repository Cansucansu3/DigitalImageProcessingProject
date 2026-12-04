"""Gameplay correspondence tests exercise both positive and conservative cases."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from evaluation.gameplay_targets import logical_counts
from integration.game_interaction import feedback_markers, score_click
from integration.game_targets import gameplay_target_ids
from integration.gameplay import detect_game_pair

ROOT = Path(__file__).resolve().parents[1]
BOXES = [(8, 12, 14, 16), (34, 12, 14, 16)]


def fixture(kind):
    a = np.full((46, 92, 3), (80, 160, 75), dtype=np.uint8)
    b = a.copy()
    obj = np.full((16, 14, 3), (45, 50, 210), dtype=np.uint8)
    cv2.circle(obj, (4, 6), 3, (235, 235, 230), -1)
    cv2.line(obj, (2, 13), (11, 13), (20, 25, 40), 2)
    a[12:28, 8:22] = obj
    b[12:28, 34:48] = obj[:, ::-1] if kind == "mirror" else obj
    boxes = list(BOXES)
    if kind == "unrelated":
        b[12:28, 34:48] = (218, 145, 30)
    if kind == "flat":
        a[12:28, 8:22] = b[12:28, 34:48] = (45, 50, 210)
    if kind == "ambiguous":
        b[12:28, 56:70] = obj
        boxes.append((56, 12, 14, 16))
    mask = np.any(a != b, axis=-1).astype(np.uint8) * 255
    return a, b, mask, boxes


@pytest.mark.parametrize("kind", ["translation", "mirror"])
def test_displacement_shares_one_target(kind):
    a, b, mask, boxes = fixture(kind)
    original = mask.copy()
    assert gameplay_target_ids(a, b, mask, boxes) == (0, 0)
    assert gameplay_target_ids(b, a, mask, boxes) == (0, 0)
    assert boxes == BOXES
    assert np.array_equal(mask, original)


@pytest.mark.parametrize("kind", ["unrelated", "flat", "ambiguous"])
def test_close_but_unproven_changes_stay_independent(kind):
    a, b, mask, boxes = fixture(kind)
    assert gameplay_target_ids(a, b, mask, boxes) == tuple(range(len(boxes)))


@pytest.mark.parametrize("site,side", [(0, "a"), (0, "b"), (1, "a"), (1, "b")])
def test_click_either_displacement_site_once(site, side):
    def click(index, panel):
        x, y, w, h = BOXES[index]
        return {"x": x + w / 2, "y": y + h / 2, "side": panel, "width": 92, "height": 46}

    options = {"hit_points": 10, "miss_penalty": 2, "target_ids": (0, 0)}
    state = score_click(click(site, side), (46, 92), BOXES, set(), 0, **options)
    assert state == ({0}, 10, "found")
    other = "a" if side == "b" else "b"
    assert score_click(click(1 - site, other), (46, 92), BOXES, *state[:2], **options) == (
        {0}, 10, "duplicate"
    )
    markers = feedback_markers(BOXES, {0}, False, (46, 92), target_ids=(0, 0))
    assert [(m["id"], m["target_id"], m["kind"]) for m in markers] == [
        (0, 0, "found"), (1, 0, "found")
    ]


def test_logical_metrics_penalize_a_false_merge():
    truth = {"first": BOXES[0], "second": BOXES[1]}
    assert logical_counts(BOXES, (0, 1), truth) == (2, 0, 0)
    assert logical_counts(BOXES, (0, 0), truth) == (1, 0, 1)


def test_real_bird_groups_only_the_two_displacement_sites():
    path = ROOT / "data/pairs/01-bird"
    a, b = (cv2.imread(str(path / f"image_{side}.png")) for side in ("a", "b"))
    result = detect_game_pair(a, b)
    assert gameplay_target_ids(result["image_a"], result["image_b"], result["binary_mask"],
                               result["boxes"]) == (0, 1, 2, 3, 3, 5)

def test_nearby_independent_sites_can_both_score():
    a, b, mask, boxes = fixture("unrelated")
    ids = gameplay_target_ids(a, b, mask, boxes)
    found, score = set(), 0
    for index, (x, y, width, height) in enumerate(boxes):
        event = {"x": x + width / 2, "y": y + height / 2, "side": "ab"[index],
                 "width": a.shape[1], "height": a.shape[0]}
        found, score, outcome = score_click(
            event, a.shape, boxes, found, score, hit_points=10, miss_penalty=2, target_ids=ids,
        )
        assert outcome == "found"
    assert found == {0, 1}
    assert score == 20
