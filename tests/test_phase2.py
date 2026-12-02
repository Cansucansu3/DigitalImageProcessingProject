from dataclasses import replace
import cv2
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from difference_detection.image_io import read_image
from evaluation.annotation_data import Annotation, Case, dataset, load, next_region_id, save, source_point
from evaluation.metrics import scored_pixels
from evaluation.phase2 import V1, completed_cases, evaluate, run_method
from evaluation.phase2_optimize import GRID, choose, leave_one_pair_out
from evaluation.region_metrics import false_positive_regions, matched_regions, proposal_metrics, region_recall
from evaluation.simple_detection import ROOT, encode_png


def case_fixture(tmp_path, *, control=False):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    image = np.arange(6 * 7 * 3, dtype=np.uint8).reshape(6, 7, 3)
    encode_png(inputs / "image_a.png", image)
    encode_png(inputs / "image_b.png", image.copy())
    return Case("fixture", inputs, tmp_path / "annotation", control)


def polygon(region, points, layer="difference"):
    return {"kind": "polygon", "layer": layer, "region": region, "points": points, "radius": 1}


def test_automatic_box_ids_skip_legacy_and_existing_region_ids():
    marks = [
        {"layer": "difference", "region": "difference-1"},
        {"layer": "difference", "region": "difference-07"},
        {"layer": "ignore", "region": "difference-99"},
    ]
    assert next_region_id([]) == "difference-01"
    assert next_region_id(marks) == "difference-08"


def test_source_coordinates_with_offset_zoom_and_rounded_dimensions():
    assert source_point(30, 20, 30, 20, 11, 7, 7, 4) == (0, 0)
    assert source_point(40, 26, 30, 20, 11, 7, 7, 4) == (6, 3)
    assert source_point(41, 27, 30, 20, 11, 7, 7, 4) is None
    assert source_point(-9, 90, 30, 20, 11, 7, 7, 4, clamp=True) == (0, 3)
    assert source_point(0, 0, 0, 0, 2, 2, 5, 5) == (1, 1)


def test_annotation_roundtrip_native_lossless_and_ignore(tmp_path):
    case = case_fixture(tmp_path)
    actions = [
        polygon("move", [[0, 0], [2, 0], [0, 2]]),
        polygon("move", [[4, 3], [6, 3], [6, 5]]),
        polygon("", [[2, 1], [3, 1], [2, 2]], "ignore"),
    ]
    annotation = Annotation((6, 7), actions)
    save(case, annotation)
    assert list(completed_cases("development", [case])) == []
    resumed = load(case, (6, 7))
    assert resumed.actions == actions
    save(case, resumed, "complete")
    truth, ignore, regions = resumed.masks()
    assert truth[0, 0] == truth[5, 6] == 255
    assert ignore[1, 2] == 255
    assert list(regions) == ["move"]
    exported = read_image(case.output / "ground_truth.png", cv2.IMREAD_UNCHANGED)
    assert exported.dtype == np.uint8 and set(np.unique(exported)) == {0, 255}
    assert_array_equal(truth, exported)
    assert len(list(completed_cases("development", [case]))) == 1
    encode_png(case.output / "ground_truth.png", np.zeros_like(truth))
    with pytest.raises(ValueError, match="does not match"):
        load(case, (6, 7))


def test_identical_control_gate_and_empty_metrics(tmp_path):
    case = case_fixture(tmp_path, control=True)
    with pytest.raises(ValueError, match="reserved"):
        save(case, Annotation((6, 7)), "complete")
    save(case, Annotation((6, 7)), "verified_control")
    records = list(completed_cases("development", [case]))
    mask = records[0][3]
    assert not mask.any()
    with pytest.raises(ValueError, match="manual annotation"):
        evaluate(records, tmp_path / "results")
    assert not (tmp_path / "results").exists()
    report = scored_pixels(mask, mask)
    assert report["tn"] == 42
    assert report["precision"] == report["recall"] == report["iou"] == report["f1"] == 1


def test_ignored_pixels_do_not_enter_confusion_matrix():
    pred = np.array([[255, 255, 0, 0, 255]], np.uint8)
    truth = np.array([[255, 0, 255, 0, 255]], np.uint8)
    ignore = np.array([[0, 0, 0, 0, 255]], np.uint8)
    report = scored_pixels(pred, truth, ignore)
    assert [report[k] for k in ("tp", "fp", "tn", "fn", "ignored_pixels")] == [1, 1, 1, 1, 1]
    assert report["iou"] == pytest.approx(1 / 3)
    assert report["f1"] == report["false_positive_rate"] == report["false_negative_rate"] == .5
    with pytest.raises(ValueError, match="No valid pixels"):
        scored_pixels(pred, truth, np.full_like(truth, 255))


def test_region_coverage_and_one_to_one_proposals():
    a = np.array([[255, 255, 0, 0, 0]])
    b = np.array([[0, 0, 255, 255, 0]])
    ignored = np.array([[0, 0, 0, 0, 255]])
    hidden = ignored.copy()
    prediction = np.array([[255, 0, 0, 0, 255]])
    regions = {"found": a, "missed": b, "ignored": hidden}
    report = region_recall(prediction, regions, ignored, fraction=.5)
    assert report["region_recall"] == .5
    assert report["missed_regions"] == ["missed"]
    assert report["fully_ignored_regions"] == ["ignored"]
    assert region_recall(prediction, regions, ignored, fraction=.51)["detected_regions"] == 0
    proposals = proposal_metrics([a, a], regions, ignored)
    assert proposals["proposal_matches"] == 1
    assert proposals["proposal_precision"] == proposals["proposal_f1"] == .5


def test_fragmented_prediction_and_false_positive_component_ignore():
    truth = np.zeros((4, 9), np.uint8)
    truth[0, :5] = 255
    prediction = np.zeros_like(truth)
    prediction[0, [0, 4, 8]] = 255
    prediction[3, 7] = 255
    ignore = np.zeros_like(truth)
    ignore[3, 7] = 255
    report = region_recall(prediction, {"one edit": truth}, ignore, fraction=.4)
    assert report["detected_regions"] == 1
    assert false_positive_regions(prediction, truth, ignore) == {
        "predicted_regions": 3, "false_positive_regions": 1,
    }


def test_complete_annotations_exclude_invalid_overlap_and_verify_reference(tmp_path):
    case = case_fixture(tmp_path)
    valid = np.full((6, 7), 255, np.uint8)
    valid[0] = 0
    encode_png(case.validity, valid)
    save(case, Annotation(valid.shape, [polygon("border", [[0, 0], [3, 0], [3, 1]])]), "complete")
    _, _, _, truth, ignore, _, overlap, _ = next(completed_cases("development", [case]))
    assert truth[0].any() and (ignore[0] == 255).all()
    assert_array_equal(overlap, valid == 255)
    valid[0, 0] = 255
    encode_png(case.validity, valid)
    with pytest.raises(ValueError, match="current Image A reference"):
        load(case, valid.shape)


def test_parameter_selection_is_order_invariant_and_excludes_held_out_pair():
    assert len(GRID) == len(set(GRID)) == 400
    assert V1 in GRID
    other = replace(V1, radius=2)
    def score(value):
        return {"f1": None, "iou": None, "region_recall": value,
                "region_f1": value, "region_precision": value}
    data = {V1: {"A": score(.99), "B": score(.1), "C": score(.1)},
            other: {"A": score(.01), "B": score(.4), "C": score(.4)}}
    assert choose(data, ["B", "C"]) == choose(dict(reversed(list(data.items()))), ["C", "B"])
    assert choose(data, ["A", "B", "C"])[0] == V1
    folds = leave_one_pair_out(data, ["C", "A", "B"])
    assert folds[0]["held_out_pair"] == "A" and folds[0]["training_pairs"] == "B|C"
    assert folds[0]["radius"] == 2 and folds[0]["region_f1"] == .01 and folds[0]["f1"] is None


def test_box_round_trip_and_evaluation_does_not_report_pixel_scores(tmp_path):
    case = case_fixture(tmp_path)
    actions = [{"kind": "box", "layer": "difference", "region": "one",
                "points": [[5, 4], [1, 1]], "radius": 1},
               polygon("exact", [[0, 0], [1, 0], [0, 1]])]
    save(case, Annotation((6, 7), actions), "complete")
    resumed = load(case, (6, 7))
    assert resumed.box_ids == {"one"}
    assert resumed.masks()[0][2, 2] == 0
    assert resumed.masks(include_boxes=True)[2]["one"][2, 2] == 255
    output = tmp_path / "results"
    rows = evaluate(completed_cases("development", [case]), output)
    assert all(row["f1"] is None and row["tp"] is None for row in rows)
    assert all(row["region_recall"] == 0 and row["missed_regions"] == ["exact", "one"] for row in rows)
    assert (output / "evaluation_preview.png").is_file()


def test_stricter_box_hits_reject_specks_but_allow_fragments_to_pool():
    truth = np.full((10, 10), 255, np.uint8)
    prediction = np.zeros_like(truth)
    ignored = np.zeros_like(truth)
    prediction[0, 0] = 255
    targets = {"box": truth}
    assert matched_regions(prediction, targets, ignored, box_ids=targets)["detected_regions"] == 1
    rules = dict(box_ids=targets, minimum_box_pixels=3, minimum_box_fraction=.05)
    rejected = matched_regions(prediction, targets, ignored, **rules)
    assert rejected["missed_regions"] == ["box"] and rejected["false_positive_regions"] == 1
    prediction[0, :2] = prediction[-1, -3:] = 255
    accepted = matched_regions(prediction, targets, ignored, **rules)
    assert accepted["detected_regions"] == 1 and accepted["false_positive_regions"] == 0


def test_box_matching_groups_fragments_and_prevents_double_credit():
    p = np.zeros((3, 12), np.uint8)
    p[0, [0, 3, 11]] = 255
    a, b = np.zeros_like(p), np.zeros_like(p)
    a[:, :6] = 255
    b[:, :4] = 255
    report = matched_regions(p, {"a": a, "b": b}, np.zeros_like(p), box_ids={"a", "b"})
    assert report["detected_regions"] == 1 and report["missed_regions"] == ["b"]
    assert report["false_positive_regions"] == 1
    assert report["region_precision"] == report["region_recall"] == report["region_f1"] == .5


@pytest.mark.parametrize("case", dataset("development"))
def test_phase2_v2_is_pixel_identical_to_published_masks(case):
    a, b = case.images()
    actual, runtime = run_method(a, b, "v2", case.valid_mask(a.shape[:2]))
    published = read_image(ROOT / "outputs/final_masks_v2" / f"{case.name}.png", cv2.IMREAD_UNCHANGED)
    assert runtime >= 0
    assert_array_equal(actual, published)
