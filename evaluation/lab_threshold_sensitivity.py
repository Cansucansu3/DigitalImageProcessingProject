"""Evaluate a shared Otsu multiplier and minimum threshold grid on real crops."""
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from difference_detection.image_io import read_image
from .lab_refinement import lab_image, symmetric_local_distance
from .simple_detection import PAIRS, ROOT, STATUS, encode_png, otsu_cutoff, overlay, write_csv

RADII = (1, 2)
MULTIPLIERS = (1.0, 1.15, 1.30, 1.50)
FLOORS = (2.3, 5, 8, 10, 15)

# Fixed review rectangles from visual inspection. They do not enter detection.
REVIEW = {
    "01-bird": {
        "tree edges and removed knot": (0, 6, 77, 198),
        "unchanged eye boundaries": (163, 141, 242, 215),
    },
    "04-big-ben": {
        "aircraft": (393, 603, 433, 631),
        "far clock hands": (241, 476, 285, 539),
        "spire ornament": (197, 108, 234, 157),
        "flag": (489, 630, 525, 679),
    },
    "06-dollhouse": {"shared roof linework": (120, 3, 425, 56)},
    "09-underwater": {
        "fish recoloring": (200, 169, 366, 276),
        "clam recoloring": (644, 266, 767, 380),
        "added cloud": (360, 9, 448, 63),
    },
}


def matched_distance(a: np.ndarray, b: np.ndarray, radius: int) -> np.ndarray:
    """Take the larger of the two directed nearest-color distances at each pixel."""
    if radius == 1:
        return symmetric_local_distance(a, b)
    height, width = a.shape[:2]
    forward = np.full((height, width), np.inf, dtype=np.float32)
    reverse = forward.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            overlap_h, overlap_w = height - abs(dy), width - abs(dx)
            if min(overlap_h, overlap_w) <= 0:
                continue
            ay, ax = max(0, -dy), max(0, -dx)
            by, bx = max(0, dy), max(0, dx)
            src = np.s_[ay:ay + overlap_h, ax:ax + overlap_w]
            dst = np.s_[by:by + overlap_h, bx:bx + overlap_w]
            delta = a[src] - b[dst]
            squared = np.einsum("ijk,ijk->ij", delta, delta)
            np.minimum(forward[src], squared, out=forward[src])
            np.minimum(reverse[dst], squared, out=reverse[dst])
    return np.sqrt(np.maximum(forward, reverse))


def case_key(radius: int, multiplier: float, minimum: float) -> str:
    return f"r{radius}_m{multiplier:.2f}_min{minimum:g}".replace(".", "p")


def draw_text(canvas, text, x, y, scale=0.55):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25),
                1, cv2.LINE_AA)


def show_full(canvas, image, x, y, width, height, *, binary=False):
    ih, iw = image.shape[:2]
    scale = min(width / iw, height / ih)
    shape = (max(1, round(iw * scale)), max(1, round(ih * scale)))
    interpolation = cv2.INTER_NEAREST if binary else cv2.INTER_AREA
    miniature = cv2.resize(image, shape, interpolation=interpolation)
    if miniature.ndim == 2:
        miniature = cv2.cvtColor(miniature, cv2.COLOR_GRAY2BGR)
    xpos, ypos = x + (width - shape[0]) // 2, y + (height - shape[1]) // 2
    canvas[ypos:ypos + shape[1], xpos:xpos + shape[0]] = miniature


def grid_sheet(path, title, a, b, cases, subtitles):
    """Save full-image previews, aspect-fit without crop or mask blending."""
    column = 320
    canvas = np.full((870, column * len(cases), 3), 245, np.uint8)
    draw_text(canvas, f"{title} | {STATUS}", 15, 28, 0.60)
    for index, image in enumerate((a, b)):
        x = 15 + 310 * index
        draw_text(canvas, f"Image {'AB'[index]}", x, 57)
        show_full(canvas, image, x, 63, 290, 207)
    for index, ((mask, tinted), subtitle) in enumerate(zip(cases, subtitles)):
        x = index * column + 8
        draw_text(canvas, subtitle[0], x, 296)
        draw_text(canvas, subtitle[1], x, 319, 0.50)
        draw_text(canvas, "Binary mask", x, 343)
        show_full(canvas, mask, x, 352, 304, 221, binary=True)
        draw_text(canvas, "Overlay on A", x, 602)
        show_full(canvas, tinted, x, 613, 304, 241)
    encode_png(path, canvas)


def run_pair(name: str, output: Path, rows: list[dict], review_rows: list[dict]) -> None:
    identical = name.endswith("-identical")
    source = ROOT / "data/pairs" / ("01-bird" if identical else name)
    inputs = (source / "image_a.png", source / ("image_a.png" if identical else "image_b.png"))
    a, b = (read_image(path) for path in inputs)
    if a.shape != b.shape:
        raise ValueError(f"Crop dimensions differ for {name}")
    lab_a, lab_b = lab_image(a), lab_image(b)
    folder = output / name
    folder.mkdir()
    (folder / "masks").mkdir()
    (folder / "overlays").mkdir()
    (folder / "sheets").mkdir()
    for label, path in zip("ab", inputs):
        shutil.copyfile(path, folder / f"image_{label}.png")
    crop = json.loads((source / "crop.json").read_text(encoding="utf-8"))
    warnings = [] if identical else crop["warnings"]
    radius_one = None
    for radius in RADII:
        values = matched_distance(lab_a, lab_b, radius)
        if radius == 1:
            radius_one = values
        else:
            assert np.all(values <= radius_one)
        if identical:
            assert not values.any()
        np.save(folder / f"r{radius}_difference.npy", values, allow_pickle=False)
        otsu, _ = otsu_cutoff(values, 0.0)
        for multiplier in MULTIPLIERS:
            cases, subtitles = [], []
            for minimum in FLOORS:
                key = case_key(radius, multiplier, minimum)
                threshold = max(minimum, multiplier * otsu)
                mask = (values > threshold).astype(np.uint8) * 255
                mask_path = folder / "masks" / f"{key}.png"
                encode_png(mask_path, mask)
                saved = read_image(mask_path, cv2.IMREAD_UNCHANGED)
                assert saved.dtype == np.uint8 and set(np.unique(saved)) <= {0, 255}
                np.testing.assert_array_equal(saved, mask)
                if identical:
                    assert not saved.any()
                tinted = overlay(a, mask)
                encode_png(folder / "overlays" / f"{key}.png", tinted)
                count = int(np.count_nonzero(saved))
                percentage = 100 * count / saved.size
                rows.append({
                    "pair": name, "configuration": key, "radius": radius,
                    "multiplier": multiplier, "minimum_lab": minimum, "otsu_lab": otsu,
                    "final_threshold_lab": threshold, "floor_changed_threshold": minimum > multiplier * otsu,
                    "detected_pixels": count, "detected_percentage": percentage,
                    "alignment_warnings": " | ".join(warnings), "status": STATUS,
                })
                for label, (x0, y0, x1, y1) in REVIEW.get(name, {}).items():
                    region = saved[y0:y1, x0:x1]
                    review_rows.append({
                        "pair": name, "area": label, "bounds_xyxy": f"{x0} {y0} {x1} {y1}",
                        "configuration": key, "detected_pixels_in_review_crop": int(np.count_nonzero(region)),
                    })
                cases.append((mask, tinted))
                subtitles.append((f"Minimum {minimum:g} LAB | final {threshold:.2f}",
                                  f"{count:,} pixels | {percentage:.2f}%"))
            sheet_id = f"r{radius}_m{multiplier:.2f}".replace(".", "p")
            grid_sheet(folder / "sheets" / f"{sheet_id}.png",
                       f"{name} | Radius {radius} | Otsu x {multiplier:.2f} ({otsu:.2f} LAB)",
                       a, b, cases, subtitles)
    print(f"{name}: 40 masks, overlays, and eight full-image sheets", flush=True)


def main():
    output = ROOT / "outputs/lab_threshold_sensitivity"
    output.mkdir(parents=True)
    rows, regions = [], []
    for name in PAIRS:
        run_pair(name, output, rows, regions)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "review_crop_counts.csv", regions)


if __name__ == "__main__":
    main()

