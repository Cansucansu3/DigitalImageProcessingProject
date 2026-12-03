"""End-to-end test: raw image pair -> Naz preprocessing -> Seray V3 -> Region Processing.

Runs the PATCHED gameplay.detect_game_pair (region_processing/integration_patch/gameplay.py)
inside a checkout of the team repository, so masks are generated automatically
(not read from the V3 handoff PNGs).

Usage (from the team repository root):
    python region_processing/test_full_pipeline.py
    python region_processing/test_full_pipeline.py --repo PATH_TO_TEAM_REPO   # from elsewhere

PATH_TO_TEAM_REPO = a checkout of Cansucansu3/DigitalImageProcessingProject
(needs dip_project/, difference_detection/ and data/pairs/).
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def load_patched_gameplay(repo):
    sys.path.insert(0, str(repo))        # dip_project, difference_detection
    sys.path.insert(0, str(PROJECT))     # region_processing
    spec = importlib.util.spec_from_file_location(
        "patched_gameplay", HERE / "integration_patch" / "gameplay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=PROJECT, type=Path,
                        help="team repository root (default: the folder containing region_processing)")
    parser.add_argument("--handoff", default=None, type=Path)
    parser.add_argument("--min-region-area", type=int, default=60, help="game difficulty (60/200/500)")
    args = parser.parse_args()

    gameplay = load_patched_gameplay(args.repo.resolve())
    from region_processing.evaluate_v3 import load_pair, box_metrics, rates, default_handoff
    if args.handoff is None:
        args.handoff = default_handoff()

    TP = FP = FN = 0
    all_ok = True
    for folder in sorted(p for p in args.handoff.iterdir() if (p / "binary_mask.png").exists()):
        name = folder.name
        control = name.endswith("-identical")
        pair_dir = args.repo / "data" / "pairs" / name.replace("-identical", "")
        a = cv2.imread(str(pair_dir / "image_a.png"))
        b = a.copy() if control else cv2.imread(str(pair_dir / "image_b.png"))
        if a is None or b is None:
            print(f"{name}: image pair not found in {pair_dir}")
            all_ok = False
            continue

        result = gameplay.detect_game_pair(a, b, min_region_area=args.min_region_area)
        boxes = result["boxes"]

        # Format checks: exactly what app.py expects
        h, w = a.shape[:2]
        assert isinstance(boxes, list)
        for box in boxes:
            assert isinstance(box, tuple) and len(box) == 4 and all(type(v) is int for v in box), box
            x, y, bw, bh = box
            assert 0 <= x and 0 <= y and bw > 0 and bh > 0 and x + bw <= w and y + bh <= h, box
        for i, p in enumerate(boxes):            # no two boxes overlap -> clicks are unambiguous
            for q in boxes[i + 1:]:
                assert not (p[0] < q[0] + q[2] and q[0] < p[0] + p[2] and
                            p[1] < q[1] + q[3] and q[1] < p[1] + p[3]), (p, q)
        assert result["grouped_mask"].dtype == np.uint8 and set(np.unique(result["grouped_mask"])) <= {0, 255}

        stored_mask, _, truth, _ = load_pair(folder)
        live = (result["binary_mask"] > 0)
        same = int(np.count_nonzero(live != (stored_mask > 0)))

        if control:
            ok = len(boxes) == 0
            all_ok &= ok
            print(f"{name:18s} control: {len(boxes)} boxes ({'OK' if ok else 'FAIL'}); "
                  f"live V3 mask differs from handoff in {same} px")
            continue
        m = box_metrics(boxes, truth)
        TP += m["tp"]; FP += m["fp_unmatched"] + m["fp_duplicates"]; FN += m["fn"]
        print(f"{name:18s} boxes {len(boxes):2d}  found {m['tp']:2d}/{len(truth):2d}  "
              f"FP {m['fp_unmatched']}+{m['fp_duplicates']}dup  missed {m['missed'] or '-'}  "
              f"| live V3 mask differs from handoff in {same} px  ({result['alignment_method']})")

    p, r, f = rates(TP, FP, FN)
    print(f"\nEND-TO-END (min_region_area={args.min_region_area}): found {TP}/{TP + FN}, "
          f"{FP} FP boxes, precision {p:.3f} recall {r:.3f} F1 {f:.3f}")
    print("Format checks (tuples of int, inside image, no overlaps, 0/255 mask): PASS")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
