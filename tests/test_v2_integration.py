from pathlib import Path

import cv2
import numpy as np
import pytest

from difference_detection.image_io import read_image
from difference_detection.lab_v1 import detect_lab_v1
from dip_project import alignment
from dip_project.image_preprocessing import equalize_brightness
from integration.dataset import build_manifest
from integration.pipeline import run_pair, save_result

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_MASKS = sorted((ROOT / "outputs/final_masks").glob("*.png"))


@pytest.mark.parametrize("published", PUBLISHED_MASKS, ids=lambda p: p.stem)
def test_selected_lab_matches_published_v1(published):
    identical = published.stem == "01-bird-identical"
    source = ROOT / "data/pairs" / ("01-bird" if identical else published.stem)
    a = read_image(source / "image_a.png")
    b = read_image(source / ("image_a.png" if identical else "image_b.png"))
    result = detect_lab_v1(a, b)
    np.testing.assert_array_equal(result.binary_mask, read_image(published, cv2.IMREAD_UNCHANGED))


def test_overlap_excludes_invalid_neighbors_as_well_as_outputs_and_otsu():
    a = np.zeros((1, 4, 3), np.uint8)
    b = a.copy()
    a[0, 1] = b[0, 0] = (0, 0, 255)
    valid = np.array([[True, False, True, True]])
    result = detect_lab_v1(a, b, valid_overlap=valid)
    assert detect_lab_v1(a, b).difference_map[0, 0] == 0
    assert result.difference_map[0, 0] > 10 and result.binary_mask[0, 0] == 255
    assert result.difference_map[0, 1] == result.binary_mask[0, 1] == 0
    changed_border = b.copy()
    changed_border[0, 1] = (255, 255, 0)
    updated = detect_lab_v1(a, changed_border, valid_overlap=valid)
    np.testing.assert_array_equal(result.difference_map, updated.difference_map)
    assert result.otsu_threshold == updated.otsu_threshold
    with pytest.raises(ValueError, match="no valid pixels"):
        detect_lab_v1(a, b, valid_overlap=np.zeros_like(valid))


def test_linear_warp_uses_actual_fractional_support_and_original_moving_dimensions():
    image = np.full((4, 5, 3), (17, 67, 113), np.uint8)
    matrix = np.array([[1., 0., .5], [0., 1., 1.], [0., 0., 1.]])
    warped, valid = alignment.warp_with_overlap(image, matrix, (6, 7))
    assert warped.shape == (6, 7, 3)
    expected = np.zeros((6, 7), bool)
    expected[1:5, 1:5] = True
    np.testing.assert_array_equal(valid, expected)
    assert (warped[~valid] != 0).all()  # Replicated pixels exist but are invalid.


def test_ecc_fallback_canonical_transform_and_bgr_export(tmp_path, monkeypatch):
    reference = np.random.default_rng(4).integers(25, 220, (15, 17, 3), dtype=np.uint8)
    moving = np.zeros_like(reference)
    moving[:, 1:] = reference[:, :-1]
    desired = np.array([[1., 0., -1.], [0., 1., 0.], [0., 0., 1.]])
    monkeypatch.setattr(alignment, "orb_transform", lambda *_: (None, 0., "no features"))
    # Exercise ECC's actual reference-to-moving inversion, without fitting tiny test data.
    inverse = np.array([[1., 0., 1.], [0., 1., 0.]], np.float32)
    monkeypatch.setattr(cv2, "findTransformECC", lambda *_: (.99, inverse))
    run = run_pair(reference, moving)
    assert run["alignment_method"] == "ECC"
    np.testing.assert_array_equal(run["transform"], desired)
    assert run["alignment_attempts"][0]["status"] == "no features"
    assert not run["valid_overlap"][:, -1].any()
    np.testing.assert_array_equal(run["image_a"], reference)
    np.testing.assert_array_equal(run["image_b"][:, :-1], reference[:, :-1])
    save_result(tmp_path, run)
    saved = read_image(tmp_path / "binary_mask.png", cv2.IMREAD_UNCHANGED)
    assert saved.dtype == np.uint8 and set(np.unique(saved)) == {0}
    np.testing.assert_array_equal(read_image(tmp_path / "preprocessed_b.png"), run["image_b"])
    np.testing.assert_array_equal(read_image(tmp_path / "valid_overlap.png", cv2.IMREAD_UNCHANGED) != 0,
                                  run["valid_overlap"])


def test_alignment_failure_reports_both_estimators_and_does_not_silently_use_identity(monkeypatch):
    monkeypatch.setattr(alignment, "orb_transform", lambda *_: (None, 0., "no matches"))
    monkeypatch.setattr(alignment, "ecc_transform", lambda *_: (None, None, "no convergence"))
    with pytest.raises(alignment.AlignmentError, match="ORB.*no matches.*ECC.*no convergence") as error:
        run_pair(np.zeros((8, 9, 3), np.uint8), np.ones((8, 9, 3), np.uint8))
    assert len(error.value.attempts) == 2


def test_brightness_uses_only_valid_pixels():
    a = np.array([[[15, 40, 100], [80, 140, 200], [60, 20, 40]]], np.uint8)
    b = a // 2
    valid = np.array([[True, True, False]])
    noisy = b.copy()
    noisy[0, 2] = 255
    corrected = equalize_brightness(a, b, valid)
    assert corrected.dtype == np.uint8
    np.testing.assert_array_equal(corrected[valid], equalize_brightness(a, noisy, valid)[valid])
    np.testing.assert_array_equal(corrected[~valid], b[~valid])


def test_manifest_excludes_preserved_duplicate_and_presentation_exports():
    manifest = build_manifest(ROOT)
    pairs = {row["pair"]: row for row in manifest["pairs"]}
    assert pairs["08-dollhouse-duplicate"]["duplicate_of"] == "06-dollhouse"
    assert not pairs["08-dollhouse-duplicate"]["run_candidate"]
    assert pairs["naz-medium-level-01"]["requires_unequal_input_registration"]
    assert pairs["01-bird-identical"]["identical_control"]
    demo = [asset for asset in manifest["assets"] if asset["path"].startswith("dip_project/outputs/")]
    assert len(demo) == 7
    assert {item["stage"] for item in demo} == {"presentation_or_processed_export_excluded"}
