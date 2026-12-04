"""Compare scientific regions and logical gameplay targets on the development set."""

from pathlib import Path

import cv2

from evaluation.simple_detection import PAIRS
from integration.game_targets import gameplay_target_ids
from integration.gameplay import detect_game_pair
from region_processing.evaluate_v3 import box_metrics, load_pair, rates


def logical_counts(boxes, target_ids, truth):
    """One TP at most per target; use the first eligible member in region order."""
    assignments = {target_id: None for target_id in target_ids}
    for box, target_id in zip(boxes, target_ids, strict=True):
        if assignments[target_id] is not None:
            continue
        match = box_metrics([box], truth)
        assignments[target_id] = next((name for name in truth if name not in match["missed"]), None)
    found = {name for name in assignments.values() if name is not None}
    return len(found), len(assignments) - len(found), len(truth) - len(found)


def main():
    root = Path(__file__).resolve().parents[1]
    rows = []
    print("Pair                 Regions/targets   Region TP/FP/FN   Game TP/FP/FN")
    for name in PAIRS:
        control = name.endswith("-identical")
        path = root / "data/pairs" / name.removesuffix("-identical")
        a = cv2.imread(str(path / "image_a.png"))
        b = a if control else cv2.imread(str(path / "image_b.png"))
        result = detect_game_pair(a, b)
        boxes = result["boxes"]
        target_ids = gameplay_target_ids(result["image_a"], result["image_b"], result["binary_mask"], boxes)
        _, _, truth, _ = load_pair(root / "outputs/sumeyra_handoff_v3" / name)
        baseline = box_metrics(boxes, truth)
        raw = baseline["tp"], baseline["fp_unmatched"] + baseline["fp_duplicates"], baseline["fn"]
        logical = logical_counts(boxes, target_ids, truth)
        if not control:
            rows.append((raw, logical))
        print(f"{name:20} {len(boxes):3}/{len(set(target_ids)):<3}          {str(raw):17} {logical}")
    for label, counts in zip(("Region / baseline game", "Logical game"), zip(*rows)):
        tp, fp, fn = map(sum, zip(*counts))
        p, r, f1 = rates(tp, fp, fn)
        print(f"{label}: TP={tp} FP={fp} FN={fn} precision={p:.3f} recall={r:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    main()
