"""Run four independent classical detectors on the saved real puzzle crops."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from skimage.filters import threshold_otsu

from difference_detection.image_io import read_image

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ("01-bird", "02-park", "04-big-ben", "05-harbor", "06-dollhouse",
         "07-beach", "09-underwater", "01-bird-identical")
METHODS = ("absolute_fixed", "absolute_otsu", "lab_otsu", "weighted_lab_mad")
TITLES = ("Absolute + fixed", "Absolute + Otsu", "CIELAB + Otsu",
          "Weighted CIELAB + MAD")
LAB_LIGHTNESS_WEIGHT = 0.48
FIXED_CUTOFF = 20.0
GRAY_FLOOR = 5.0
LAB_FLOOR = 2.3
MAD_MULTIPLIER = 3.0
MAD_EPSILON = 1e-6
STATUS = "Preliminary results without Naz's preprocessing"


@dataclass
class Measurement:
    difference: np.ndarray
    mask: np.ndarray
    cutoff: float
    runtime_seconds: float
    details: dict


def lab_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return signed channel differences in standard floating-point CIELAB units."""
    return (cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
            - cv2.cvtColor(b.astype(np.float32) / 255, cv2.COLOR_BGR2LAB))


def otsu_cutoff(values: np.ndarray, floor: float) -> tuple[float, dict]:
    """Use Otsu with an absolute noise floor and abstain on constant maps."""
    maximum = float(values.max())
    if values.min() == maximum:
        return max(floor, maximum), {"constant_map": True}
    raw = float(threshold_otsu(values))
    return max(floor, raw), {"raw_otsu": raw, "absolute_floor": floor}


def mad_cutoff(values: np.ndarray) -> tuple[float, dict]:
    """Use raw weighted LAB units so a high cutoff does not create a clipping tie."""
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    spread = 1.4826 * mad if mad > MAD_EPSILON else 0.0
    return max(LAB_FLOOR, median + MAD_MULTIPLIER * spread), {
        "median": median, "raw_mad": mad, "scaled_mad": spread,
        "absolute_floor": LAB_FLOOR, "multiplier": MAD_MULTIPLIER,
    }


def measure(a: np.ndarray, b: np.ndarray, method: str) -> Measurement:
    """Time a standalone detector from color conversion through binary mask creation."""
    started = perf_counter()
    if method in ("absolute_fixed", "absolute_otsu"):
        a_gray, b_gray = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (a, b))
        values = cv2.absdiff(a_gray, b_gray).astype(np.float32)
        if method == "absolute_fixed":
            cutoff, details = FIXED_CUTOFF, {}
        else:
            cutoff, details = otsu_cutoff(values, GRAY_FLOOR)
    else:
        delta = lab_delta(a, b)
        if method == "lab_otsu":
            values = np.linalg.norm(delta, axis=2)
            cutoff, details = otsu_cutoff(values, LAB_FLOOR)
        else:
            delta[:, :, 0] *= LAB_LIGHTNESS_WEIGHT
            values = np.linalg.norm(delta, axis=2)
            cutoff, details = mad_cutoff(values)
    mask = (values > cutoff).astype(np.uint8) * 255
    return Measurement(values, mask, cutoff, perf_counter() - started, details)


def encode_png(path: Path, pixels: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    path.write_bytes(encoded.tobytes())


def overlay(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    selected = mask == 255
    display = a.copy()
    display[selected] = np.rint(0.5 * a[selected] + (0, 0, 127.5)).astype(np.uint8)
    return display


def comparison(path, name, a, b, results, overlays):
    figure = Figure(figsize=(15, 12), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{name} | {STATUS}")
    grid = figure.add_gridspec(4, 4)
    for start, image in ((0, a), (2, b)):
        axis = figure.add_subplot(grid[0, start:start + 2])
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
        axis.set_title("Image A" if start == 0 else "Image B")
        axis.axis("off")
    for col, (method, title) in enumerate(zip(METHODS, TITLES)):
        result = results[method]
        gray = col < 2
        units = "gray levels" if gray else "LAB units"
        top = 40 if gray else 30
        axis = figure.add_subplot(grid[1, col])
        heat = axis.imshow(result.difference, cmap="magma", vmin=0, vmax=top,
                           interpolation="nearest")
        axis.set_title(f"{title}\nThreshold {result.cutoff:.2f} {units}")
        axis.axis("off")
        figure.colorbar(heat, ax=axis, shrink=0.65, ticks=(0, top / 2, top))
        axis = figure.add_subplot(grid[2, col])
        axis.imshow(result.mask, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(f"Mask | {100 * np.count_nonzero(result.mask) / result.mask.size:.2f}%")
        axis.axis("off")
        axis = figure.add_subplot(grid[3, col])
        axis.imshow(cv2.cvtColor(overlays[method], cv2.COLOR_BGR2RGB), interpolation="nearest")
        axis.set_title("Overlay on A")
        axis.axis("off")
    figure.savefig(path, dpi=110)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    folder = ROOT / "outputs/simple_detection_tests"
    if folder.exists():
        raise FileExistsError(f"Move the earlier experiment directory before starting a new run: {folder}")
    folder.mkdir(parents=True)
    rows, lightness_rows = [], []
    for index, name in enumerate(PAIRS):
        identical = name.endswith("-identical")
        source = ROOT / "data/pairs" / ("01-bird" if identical else name)
        paths = (source / "image_a.png", source / ("image_a.png" if identical else "image_b.png"))
        a, b = (read_image(path) for path in paths)
        if a.shape != b.shape:
            raise ValueError(f"Crop dimensions differ for {name}")
        if index == 0:
            for method in METHODS:
                measure(a, b, method)
        results = {method: measure(a, b, method) for method in METHODS}
        target = folder / name
        target.mkdir()
        for label, path in zip("ab", paths):
            shutil.copyfile(path, target / f"image_{label}.png")
        crop = json.loads((source / "crop.json").read_text(encoding="utf-8"))
        warnings = [] if identical else crop["warnings"]
        overlays = {}
        for col, (method, result) in enumerate(results.items()):
            if identical:
                assert not result.mask.any() and not result.difference.any()
            path = target / f"{method}_mask.png"
            encode_png(path, result.mask)
            saved = read_image(path, cv2.IMREAD_UNCHANGED)
            assert saved.dtype == np.uint8 and set(np.unique(saved)) <= {0, 255}
            np.testing.assert_array_equal(saved, result.mask)
            np.save(target / f"{method}_difference.npy", result.difference, allow_pickle=False)
            overlays[method] = overlay(a, result.mask)
            encode_png(target / f"{method}_overlay.png", overlays[method])
            count = int(np.count_nonzero(saved))
            rows.append({
                "pair": name, "method": method, "width": a.shape[1], "height": a.shape[0],
                "threshold": result.cutoff, "threshold_units": "gray levels" if col < 2 else "LAB units",
                "detected_pixels": count, "detected_percentage": 100 * count / saved.size,
                "runtime_seconds": result.runtime_seconds, "alignment_warnings": " | ".join(warnings),
                "status": STATUS,
            })
        weighted = results["weighted_lab_mad"]
        unweighted = results["lab_otsu"].difference
        above_unweighted = unweighted > weighted.cutoff
        # Hold the cutoff fixed here to isolate the effect of downweighting lightness.
        assert np.all((weighted.mask == 0) | above_unweighted)
        lightness_rows.append({
            "pair": name, "shared_cutoff_lab_units": weighted.cutoff,
            "unweighted_pixels_above_cutoff": int(np.count_nonzero(above_unweighted)),
            "weighted_pixels_above_cutoff": int(np.count_nonzero(weighted.mask)),
            "pixels_removed_by_downweighting_lightness": int(np.count_nonzero(
                above_unweighted & (weighted.mask == 0))),
        })
        comparison(target / "comparison.png", name, a, b, results, overlays)
        (target / "diagnostics.json").write_text(json.dumps({
            "status": STATUS, "source_alignment_warnings": warnings,
            "methods": {m: r.details for m, r in results.items()},
        }, indent=2), encoding="utf-8")
        print(name, [(row["method"], round(row["threshold"], 3),
                      round(row["detected_percentage"], 2)) for row in rows[-4:]], flush=True)
    write_csv(folder / "summary.csv", rows)
    write_csv(folder / "lightness_sensitivity.csv", lightness_rows)


if __name__ == "__main__":
    main()

