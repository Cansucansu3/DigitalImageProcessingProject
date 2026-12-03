"""Tests for region_processing. Run with either:
    python region_processing/test_region_processor.py
    python -m pytest region_processing
"""
import sys
from pathlib import Path

import numpy as np
import cv2

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from region_processing.region_processor import (  # noqa: E402
    prepare_mask,
    clean_difference_mask,
    detect_contours,
    group_regions,
    process_difference_mask,
    find_clicked_region,
    extract_regions,
)


def box(x, y, w, h):
    """Helper: build a region dict like detect_contours returns."""
    return {"x": x, "y": y, "width": w, "height": h, "area": w * h}


# ---------------- 1. Morphology ----------------

def test_morphology_removes_noise():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (29, 29), 255, -1)   # real difference
    mask[70, 70] = 255                                  # 1x1 noise
    mask[80:82, 50:52] = 255                            # 2x2 noise

    result = clean_difference_mask(mask)

    assert result[70, 70] == 0, "Single noise pixel was NOT removed"
    assert result[80:82, 50:52].sum() == 0, "2x2 noise dot was NOT removed"
    assert (result[10:30, 10:30] == 255).all(), "Big square was damaged"
    print("PASS: morphology removes noise and keeps the big square")


def test_morphology_fills_small_hole():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (40, 40), (59, 59), 255, -1)
    mask[50, 50] = 0                                    # 1-pixel hole

    result = clean_difference_mask(mask)

    assert result[50, 50] == 255, "1-pixel hole was NOT filled"
    print("PASS: morphology fills a 1-pixel hole")


# ---------------- 2. Contours ----------------

def test_contours_exact_bounding_box():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (29, 29), 255, -1)   # 20x20 pixels

    regions = detect_contours(mask)

    assert len(regions) == 1, f"Expected 1 region, got {len(regions)}"
    r = regions[0]
    assert (r["x"], r["y"], r["width"], r["height"]) == (10, 10, 20, 20), \
        f"Wrong box: {r}"
    print("PASS: contours give the exact bounding box")


def test_contours_area_filter():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:14, 10:14] = 255   # 4x4 -> contourArea 9  (dropped)
    mask[50:56, 50:56] = 255   # 6x6 -> contourArea 25 (kept)

    regions = detect_contours(mask)

    assert len(regions) == 1, f"Expected 1 region, got {len(regions)}"
    assert regions[0]["x"] == 50, "The wrong blob was kept"
    print("PASS: contours drop small regions (area <= 20)")


def test_contours_ignore_inner_hole():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (59, 59), 255, -1)
    cv2.rectangle(mask, (30, 30), (49, 49), 0, -1)

    regions = detect_contours(mask)

    assert len(regions) == 1, f"Expected 1 region, got {len(regions)}"
    print("PASS: contours ignore holes inside a shape")


# ---------------- 3. Grouping (no morphology, no contours) ----------------

def test_group_two_close_boxes():
    groups = group_regions([box(0, 0, 10, 10), box(15, 0, 10, 10)], distance=10)
    assert groups == [[0, 0, 25, 10]], f"Got {groups}"
    print("PASS: grouping merges two close boxes")


def test_group_keeps_far_boxes_apart():
    groups = group_regions([box(0, 0, 10, 10), box(100, 100, 10, 10)], distance=10)
    assert len(groups) == 2, f"Got {groups}"
    print("PASS: grouping keeps far boxes separate")


def test_group_chain():
    # A ... B ... C : A and C are far apart, B touches both.
    # Order A, C, B is the case the OLD version got wrong.
    regions = [box(0, 0, 10, 10), box(40, 0, 10, 10), box(18, 0, 14, 10)]
    groups = group_regions(regions, distance=10)
    assert groups == [[0, 0, 50, 10]], f"Chain not merged: {groups}"
    print("PASS: grouping merges a chain A-B-C into one")


def test_group_order_does_not_matter():
    regions = [box(0, 0, 10, 10), box(40, 0, 10, 10), box(18, 0, 14, 10)]
    reversed_groups = group_regions(list(reversed(regions)), distance=10)
    assert reversed_groups == group_regions(regions, distance=10)
    print("PASS: grouping result does not depend on input order")


def test_group_empty():
    assert group_regions([]) == []
    print("PASS: grouping handles empty input")


# ---------------- 4. Interface with Seray's mask ----------------

def test_prepare_mask_formats():
    base = np.zeros((50, 60), dtype=np.uint8)
    base[10:20, 10:20] = 255

    zero_one = (base > 0).astype(np.uint8)            # 0/1 instead of 0/255
    as_bool = base > 0                                 # True/False
    as_color = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)  # 3 channels

    for name, m in [("0/255", base), ("0/1", zero_one),
                    ("bool", as_bool), ("color", as_color)]:
        out = prepare_mask(m)
        assert out.shape == (50, 60), f"{name}: wrong shape {out.shape}"
        assert out.dtype == np.uint8, f"{name}: wrong dtype {out.dtype}"
        assert set(np.unique(out)) <= {0, 255}, f"{name}: values {np.unique(out)}"
        assert (out == base).all(), f"{name}: content changed"

    try:
        prepare_mask(None)
        assert False, "None should raise an error"
    except ValueError:
        pass
    print("PASS: prepare_mask accepts 0/255, 0/1, bool, color; rejects None")


# ---------------- 5. Full pipeline + UI output ----------------

def test_pipeline_output_format():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (70, 70), 255, -1)
    cv2.rectangle(mask, (80, 50), (100, 70), 255, -1)
    cv2.rectangle(mask, (140, 120), (170, 150), 255, -1)

    regions = process_difference_mask(mask)

    assert len(regions) == 2, f"Expected 2, got {len(regions)}"
    keys = {"id", "x", "y", "width", "height", "center_x", "center_y", "area"}
    for r in regions:
        assert set(r) == keys, f"Wrong keys: {set(r)}"
    assert [r["id"] for r in regions] == [1, 2]
    assert (regions[0]["x"], regions[0]["y"], regions[0]["width"]) == (50, 50, 51)
    print("PASS: pipeline returns 2 regions in the agreed format")


def test_empty_mask():
    regions = process_difference_mask(np.zeros((100, 100), dtype=np.uint8))
    assert regions == [], f"Expected no regions, got {regions}"
    print("PASS: empty mask gives no regions (no crash)")


def test_click_detection():
    regions = [{"id": 1, "x": 50, "y": 50, "width": 20, "height": 20}]
    assert find_clicked_region(regions, 60, 60)["id"] == 1      # inside
    assert find_clicked_region(regions, 72, 60)["id"] == 1      # edge + tolerance
    assert find_clicked_region(regions, 150, 150) is None       # miss
    print("PASS: click detection finds hits and misses")


# ---------------- 6. Simulated image pair ----------------

def make_image_pair(seed=0):
    """Two 'photos' with 3 known changes + camera noise.
    Returns img1, img2 and the 3 change locations (x, y)."""
    rng = np.random.default_rng(seed)
    h, w = 300, 400

    img1 = np.zeros((h, w, 3), dtype=np.uint8)
    img1[:] = (180, 200, 220)
    for _ in range(25):  # random background shapes
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img1, (cx, cy), int(rng.integers(5, 30)), c, -1)

    img2 = img1.copy()
    changes = [(80, 70), (300, 90), (200, 230)]
    cv2.circle(img2, changes[0], 15, (0, 0, 255), -1)                  # added
    cv2.rectangle(img2, (285, 75), (315, 105), (255, 0, 0), -1)        # added
    cv2.putText(img2, "X", (190, 245), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 0), 3)                                        # thin text

    def add_noise(img):
        noise = rng.normal(0, 16, img.shape)
        return np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)

    return add_noise(img1), add_noise(img2), changes


def simple_difference_mask(img1, img2, threshold=35):
    """Stand-in for Seray's module: subtraction + threshold."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(g1, g2)
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    return mask


def test_simulated_image_pair():
    img1, img2, changes = make_image_pair()
    mask = simple_difference_mask(img1, img2)

    # Make sure the raw mask really is noisy (otherwise this test proves nothing)
    raw_blobs = len(detect_contours(prepare_mask(mask), min_area=0))
    assert raw_blobs > 3, f"Mask not noisy enough to test cleaning ({raw_blobs} blobs)"

    regions = process_difference_mask(mask)

    assert len(regions) == 3, f"Expected 3 regions, got {len(regions)}: {regions}"
    for (cx, cy) in changes:
        assert find_clicked_region(regions, cx, cy) is not None, \
            f"Change at {(cx, cy)} not covered by any region"
    print(f"PASS: simulated image pair -> {raw_blobs} noisy blobs cleaned to 3 regions, all changes covered")


# ---------------- 7. V3 pipeline: extract_regions ----------------

def test_extract_regions_output_format():
    mask = np.zeros((120, 160), np.uint8)
    cv2.rectangle(mask, (100, 70), (129, 99), 255, -1)
    cv2.rectangle(mask, (20, 20), (44, 44), 255, -1)
    out = extract_regions(mask)
    assert out["boxes"] == [(20, 20, 25, 25), (100, 70, 30, 30)], out["boxes"]  # sorted (y, x)
    assert all(type(v) is int for b in out["boxes"] for v in b)
    assert out["cleaned_mask"].dtype == np.uint8 and out["cleaned_mask"].shape == mask.shape
    assert set(np.unique(out["cleaned_mask"])) <= {0, 255}
    assert [r["id"] for r in out["regions"]] == [1, 2]
    print("PASS: extract_regions returns sorted (x, y, w, h) int tuples like app.py expects")


def test_extract_regions_respects_valid_overlap():
    mask = np.zeros((100, 100), np.uint8)
    cv2.rectangle(mask, (60, 30), (90, 60), 255, -1)
    valid = np.full((100, 100), 255, np.uint8)
    valid[:, 55:] = 0                                   # right side invalid
    assert extract_regions(mask, valid)["boxes"] == []
    print("PASS: extract_regions ignores invalid-overlap pixels")


def test_extract_regions_merges_scattered_fragments():
    mask = np.zeros((100, 100), np.uint8)
    for x, y in [(30, 30), (36, 31), (33, 37), (40, 36), (35, 43), (42, 42)]:
        mask[y:y + 3, x:x + 3] = 255                   # one object, detected in pieces
    boxes = extract_regions(mask)["boxes"]
    assert len(boxes) == 1, boxes
    print("PASS: extract_regions merges scattered fragments of one object")


def test_extract_regions_removes_isolated_noise():
    rng = np.random.default_rng(1)
    mask = np.zeros((200, 200), np.uint8)
    for _ in range(40):                                 # isolated 1-2 px specks
        x, y = rng.integers(5, 195, 2)
        mask[y, x] = 255
    assert extract_regions(mask)["boxes"] == []
    print("PASS: extract_regions removes isolated noise specks")


def test_extract_regions_border_sliver():
    sliver_only = np.zeros((100, 100), np.uint8)
    sliver_only[:, 0:2] = 255                           # alignment artifact on the edge
    assert extract_regions(sliver_only)["boxes"] == []
    real_only = np.zeros((100, 100), np.uint8)
    cv2.rectangle(real_only, (0, 40), (20, 60), 255, -1)
    assert len(extract_regions(real_only)["boxes"]) == 1
    print("PASS: thin border slivers removed, real objects at the border kept")


def test_extract_regions_no_overlapping_boxes():
    mask = np.zeros((150, 150), np.uint8)
    cv2.line(mask, (20, 20), (120, 120), 255, 6)       # diagonal object
    cv2.line(mask, (20, 120), (120, 20), 255, 6)       # crossing object
    cv2.rectangle(mask, (60, 125), (90, 145), 255, -1)
    boxes = extract_regions(mask)["boxes"]
    for i, p in enumerate(boxes):
        for q in boxes[i + 1:]:
            assert not (p[0] < q[0] + q[2] and q[0] < p[0] + p[2] and
                        p[1] < q[1] + q[3] and q[1] < p[1] + p[3]), (p, q)
    print("PASS: final boxes never overlap (every click maps to one region)")


def test_extract_regions_min_region_area():
    mask = np.zeros((100, 200), np.uint8)
    cv2.rectangle(mask, (10, 10), (19, 19), 255, -1)    # 100 px
    cv2.rectangle(mask, (100, 10), (139, 49), 255, -1)  # 1600 px
    assert len(extract_regions(mask)["boxes"]) == 2
    assert len(extract_regions(mask, min_region_area=500)["boxes"]) == 1
    print("PASS: min_region_area (game difficulty) filters small regions")


def test_extract_regions_input_types():
    base = np.zeros((80, 80), np.uint8)
    cv2.rectangle(base, (20, 20), (50, 50), 255, -1)
    expected = extract_regions(base)["boxes"]
    for m in (base > 0, (base > 0).astype(np.uint8), cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)):
        assert extract_regions(m, np.ones((80, 80), bool))["boxes"] == expected
    assert extract_regions(np.zeros((50, 50), np.uint8))["boxes"] == []
    print("PASS: extract_regions accepts bool / 0-1 / color masks and empty masks")


def test_v3_handoff_regression():
    """Locks in the measured V3 results (skipped if the handoff data is missing)."""
    from region_processing.evaluate_v3 import evaluate_pair, pair_folders, summarize, default_handoff
    handoff = default_handoff()
    if not handoff.exists():
        print("SKIP: V3 handoff data not found")
        return
    from region_processing.region_processor import DEFAULT_PARAMS
    rows = [evaluate_pair(f, dict(DEFAULT_PARAMS)) for f in pair_folders(handoff)]
    s = summarize(rows)
    by = {r["pair"]: r for r in rows}
    assert s["identical_control_has_no_boxes"]
    assert s["found"] >= 42, s
    assert s["false_positive_boxes"] <= 6, s
    assert by["01-bird"]["tp"] == 5 and by["04-big-ben"]["tp"] == 5, "small Bird/Big Ben differences lost"
    print(f"PASS: V3 regression - found {s['found']}/45, {s['false_positive_boxes']} FP boxes, "
          f"Bird 5/5, Big Ben 5/5, control empty")


if __name__ == "__main__":
    test_morphology_removes_noise()
    test_morphology_fills_small_hole()
    test_contours_exact_bounding_box()
    test_contours_area_filter()
    test_contours_ignore_inner_hole()
    test_group_two_close_boxes()
    test_group_keeps_far_boxes_apart()
    test_group_chain()
    test_group_order_does_not_matter()
    test_group_empty()
    test_prepare_mask_formats()
    test_pipeline_output_format()
    test_empty_mask()
    test_click_detection()
    test_simulated_image_pair()
    test_extract_regions_output_format()
    test_extract_regions_respects_valid_overlap()
    test_extract_regions_merges_scattered_fragments()
    test_extract_regions_removes_isolated_noise()
    test_extract_regions_border_sliver()
    test_extract_regions_no_overlapping_boxes()
    test_extract_regions_min_region_area()
    test_extract_regions_input_types()
    test_v3_handoff_regression()
    print("\nALL TESTS PASSED")
