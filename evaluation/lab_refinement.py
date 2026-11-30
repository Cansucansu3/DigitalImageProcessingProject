"""Compare pointwise and one-pixel symmetric CIELAB differences on real pairs."""
import json
from pathlib import Path
import shutil

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from difference_detection.image_io import read_image
from .simple_detection import (
    LAB_FLOOR, PAIRS, ROOT, STATUS, encode_png, otsu_cutoff, overlay, write_csv,
)

WEIGHTS = ((1.0, "100"), (0.75, "075"), (0.5, "050"))
REFERENCE = "reference"
LOCAL_STANDARD = "local_standard"


def lab_image(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def symmetric_local_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return max of the two directed nearest-neighbor distances at each pixel."""
    height, width = a.shape[:2]
    forward = np.full((height, width), np.inf, dtype=np.float32)
    reverse = forward.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if abs(dy) >= height or abs(dx) >= width:
                continue
            ya, xa = max(0, -dy), max(0, -dx)
            yb, xb = max(0, dy), max(0, dx)
            overlap_h, overlap_w = height - abs(dy), width - abs(dx)
            src = np.s_[ya:ya + overlap_h, xa:xa + overlap_w]
            dst = np.s_[yb:yb + overlap_h, xb:xb + overlap_w]
            delta = a[src] - b[dst]
            squared = np.einsum("ijk,ijk->ij", delta, delta)
            np.minimum(forward[src], squared, out=forward[src])
            np.minimum(reverse[dst], squared, out=reverse[dst])
    return np.sqrt(np.maximum(forward, reverse))


def otsu_mask(values: np.ndarray, minimum: float) -> tuple[float, np.ndarray]:
    cutoff, _ = otsu_cutoff(values, minimum)
    return cutoff, (values > cutoff).astype(np.uint8) * 255


def weight_methods(suffix: str):
    return (f"weighted_{suffix}", f"weighted_{suffix}_floor", f"weighted_local_{suffix}_floor")


def sheet(path, name, weight, a, b, columns):
    figure = Figure(figsize=(16, 11), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{name} | Lightness weight {weight:g} | {STATUS}")
    grid = figure.add_gridspec(4, 10)
    for index, image in enumerate((a, b)):
        axis = figure.add_subplot(grid[0, index * 5:(index + 1) * 5])
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
        axis.set_title(f"Image {'AB'[index]}")
        axis.axis("off")
    for index, (title, values, cutoff, mask, tinted) in enumerate(columns):
        panel = slice(2 * index, 2 * index + 2)
        axis = figure.add_subplot(grid[1, panel])
        display = axis.imshow(values, cmap="magma", vmin=0, vmax=30, interpolation="nearest")
        figure.colorbar(display, ax=axis, shrink=0.65, ticks=(0, 15, 30))
        axis.set_title(f"{title}\nCutoff {cutoff:.2f} LAB units", fontsize=10)
        axis.axis("off")
        axis = figure.add_subplot(grid[2, panel])
        axis.imshow(mask, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(f"Mask | {100 * np.count_nonzero(mask) / mask.size:.2f}%")
        axis.axis("off")
        axis = figure.add_subplot(grid[3, panel])
        axis.imshow(cv2.cvtColor(tinted, cv2.COLOR_BGR2RGB), interpolation="nearest")
        axis.set_title("Overlay on A")
        axis.axis("off")
    figure.savefig(path, dpi=105)


def main():
    output = ROOT / "outputs/lab_refinement_tests"
    output.mkdir(parents=True)
    rows = []
    for name in PAIRS:
        identical = name.endswith("-identical")
        source = ROOT / "data/pairs" / ("01-bird" if identical else name)
        inputs = (source / "image_a.png", source / ("image_a.png" if identical else "image_b.png"))
        a, b = (read_image(path) for path in inputs)
        if a.shape != b.shape:
            raise ValueError(f"Crop dimensions differ for {name}")
        a_lab, b_lab = lab_image(a), lab_image(b)
        crop = json.loads((source / "crop.json").read_text(encoding="utf-8"))
        warnings = [] if identical else crop["warnings"]
        folder = output / name
        folder.mkdir()
        for label, path in zip("ab", inputs):
            shutil.copyfile(path, folder / f"image_{label}.png")
        results = {}
        stats = {}
        for weight, suffix in WEIGHTS:
            weights = np.array([weight, 1.0, 1.0], dtype=np.float32)
            weighted_a, weighted_b = a_lab * weights, b_lab * weights
            pixel = np.linalg.norm(weighted_a - weighted_b, axis=2)
            matched = symmetric_local_distance(weighted_a, weighted_b)
            assert np.all(matched <= pixel + 1e-5)
            if identical:
                assert not pixel.any() and not matched.any()
            basic, guarded, local = weight_methods(suffix)
            experiments = [
                (basic, "Weighted + Otsu", pixel, 0.0, False),
                (guarded, "Weighted + Otsu + floor", pixel, LAB_FLOOR, False),
                (local, "Weighted + local + Otsu + floor", matched, LAB_FLOOR, True),
            ]
            if weight == 1:
                experiments.extend([
                    (REFERENCE, "Standard + Otsu", pixel, 0.0, False),
                    (LOCAL_STANDARD, "Standard + local + Otsu", matched, 0.0, True),
                ])
            for method, title, values, minimum, local_mode in experiments:
                cutoff, mask = otsu_mask(values, minimum)
                tinted = overlay(a, mask)
                mask_path = folder / f"{method}_mask.png"
                encode_png(mask_path, mask)
                saved = read_image(mask_path, cv2.IMREAD_UNCHANGED)
                assert saved.dtype == np.uint8 and set(np.unique(saved)) <= {0, 255}
                np.testing.assert_array_equal(saved, mask)
                if identical:
                    assert not saved.any()
                encode_png(folder / f"{method}_overlay.png", tinted)
                np.save(folder / f"{method}_difference.npy", values, allow_pickle=False)
                results[method] = (title, values, cutoff, mask, tinted)
                count = int(np.count_nonzero(saved))
                rows.append({
                    "pair": name, "method": method, "lightness_weight": weight,
                    "local_radius_px": int(local_mode), "absolute_floor_lab_units": minimum,
                    "otsu_threshold_lab_units": cutoff,
                    "threshold_floor_applied": minimum > 0 and cutoff == minimum,
                    "width": a.shape[1], "height": a.shape[0], "detected_pixels": count,
                    "detected_percentage": 100 * count / saved.size,
                    "alignment_warnings": " | ".join(warnings), "status": STATUS,
                })
            common_cutoff = results[guarded][2]
            original_positive = pixel > common_cutoff
            stats[suffix] = {
                "pointwise_mean": float(pixel.mean()), "matched_mean": float(matched.mean()),
                "pointwise_positive_at_pointwise_cutoff": int(np.count_nonzero(original_positive)),
                "matched_positive_at_pointwise_cutoff": int(np.count_nonzero(matched > common_cutoff)),
            }
        for weight, suffix in WEIGHTS:
            basic, guarded, local = weight_methods(suffix)
            columns = [results[key] for key in (REFERENCE, basic, guarded, LOCAL_STANDARD, local)]
            sheet(folder / f"comparison_L{suffix}.png", name, weight, a, b, columns)
        (folder / "diagnostics.json").write_text(json.dumps({
            "status": STATUS, "alignment_warnings": warnings,
            "matching_at_fixed_pointwise_cutoff": stats,
        }, indent=2), encoding="utf-8")
        print(name, [(row["method"], round(row["detected_percentage"], 3))
                     for row in rows[-11:]], flush=True)
    write_csv(output / "summary.csv", rows)


if __name__ == "__main__":
    main()

