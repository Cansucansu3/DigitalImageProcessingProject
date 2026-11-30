"""Extract lossless, equal-size puzzle panels without resampling their pixels."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
MIN_PANEL = 40


class CropError(ValueError):
    """A pair requires manual review."""


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def size(self) -> tuple[int, int]:
        return self.x1 - self.x0, self.y1 - self.y0

    def extract(self, image: np.ndarray) -> np.ndarray:
        return image[self.y0:self.y1, self.x0:self.x1]


def validate_boxes(a: Box, b: Box, shape: tuple[int, ...]) -> None:
    height, width = shape[:2]
    for label, box in (("A", a), ("B", b)):
        if not (0 <= box.x0 < box.x1 <= width and 0 <= box.y0 < box.y1 <= height):
            raise CropError(f"Crop {label} is empty or outside the source image")
    if a.size != b.size:
        raise CropError(f"Panel sizes differ: {a.size} and {b.size}")
    if (max(a.x0, b.x0) < min(a.x1, b.x1)
            and max(a.y0, b.y0) < min(a.y1, b.y1)):
        raise CropError("Crop rectangles overlap")


def runs(active: np.ndarray) -> list[tuple[int, int]]:
    changes = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return list(zip(changes[::2], changes[1::2]))


def primary_run(active: np.ndarray) -> tuple[int, int] | None:
    segments = sorted(runs(active), key=lambda span: span[1] - span[0], reverse=True)
    if not segments:
        return None
    first = segments[0]
    length = first[1] - first[0]
    if length < MIN_PANEL or any(end - start >= 0.4 * length for start, end in segments[1:]):
        return None
    return first


def panel_bounds(foreground: np.ndarray, start: int, end: int) -> Box | None:
    """Locate a dominant rectangular panel on either side of a proposed gutter."""
    panel = foreground[:, start:end]
    span = primary_run(panel.mean(axis=1) >= 0.10)
    if span is None:
        return None
    y0, y1 = span
    active = np.flatnonzero(panel[y0:y1].mean(axis=0) >= 0.10)
    if not active.size or active[-1] - active[0] + 1 < MIN_PANEL:
        return None
    x0, x1 = active[0], active[-1] + 1
    # Trimming a perpendicular margin requires evidence of a picture edge.
    if (y0 > 0 and panel[y0, x0:x1].mean() < 0.5
            or y1 < len(panel) and panel[y1 - 1, x0:x1].mean() < 0.5):
        return None
    return Box(int(start + x0), int(y0), int(start + x1), int(y1))


def candidate_boxes(colors: np.ndarray):
    """Find mostly uniform interior bands in each orientation."""
    for vertical in (False, True):
        oriented = colors.transpose(1, 0, 2) if vertical else colors
        _, length = oriented.shape[:2]
        sample = oriented[::max(1, oriented.shape[0] // 600)]
        line_colors = np.median(sample, axis=0).astype(np.int16)
        coverage = (np.abs(sample - line_colors).max(axis=2) <= 12).mean(axis=0)
        white = (sample.min(axis=2) >= 235).mean(axis=0) >= 0.90
        solid = (coverage >= 0.96) & (line_colors.min(axis=1) < 225)
        bands = [(start, end, 255, 24) for start, end in runs(white)]
        bands.extend((start, end, line_colors[(start + end) // 2], 12)
                     for start, end in runs(solid))
        for start, end, color, tolerance in bands:
            if start < 0.22 * length or end > 0.78 * length or end - start > 0.18 * length:
                continue
            foreground = np.abs(oriented - color).max(axis=2) > tolerance
            first = panel_bounds(foreground, 0, start)
            second = panel_bounds(foreground, end, length)
            if first is None or second is None:
                continue
            # The detected panels must share their perpendicular extent and touch the gutter.
            if (first.y0 != second.y0 or first.y1 != second.y1
                    or start - first.x1 > 2 or second.x0 - end > 2):
                continue
            if vertical:
                first, second = (Box(b.y0, b.x0, b.y1, b.x1) for b in (first, second))
            yield first, second


def gray_crop(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def translation_signal(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Estimate a translation signal for validation only. Pixels are never shifted."""
    if min(a.shape) < 16 or min(float(a.std()), float(b.std())) < 2:
        return 0.0, 0.0, 0.0
    # Gradients emphasize shared geometry over color and broad tonal differences.
    def edges(gray: np.ndarray) -> np.ndarray:
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        return cv2.magnitude(dx, dy)

    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(edges(a), edges(b), window)
    if not np.isfinite([dx, dy, response]).all():
        return 0.0, 0.0, 0.0
    return dx, dy, response


def similar_enough(a: np.ndarray, b: np.ndarray) -> bool:
    dx, dy, response = translation_signal(gray_crop(a), gray_crop(b))
    return bool(response >= 0.22 and abs(dx) <= 0.08 * a.shape[1]
                and abs(dy) <= 0.08 * a.shape[0])


def trim_matching_frame(image: np.ndarray, first: Box, second: Box) -> tuple[Box, Box]:
    """Remove a thin, continuous black rectangular outline shared by both panels."""
    width, height = first.size
    thicknesses = []
    for box in (first, second):
        black = gray_crop(box.extract(image)) <= 40
        edges = (black.mean(axis=1), black[::-1].mean(axis=1),
                 black.mean(axis=0), black[:, ::-1].mean(axis=0))
        thicknesses.append(tuple(next((i for i in range(4) if edge[i] < 0.98), 4)
                                 for edge in edges))
    top, bottom, left, right = thicknesses[0]
    if thicknesses[0] != thicknesses[1] or not all(1 <= n <= 3 for n in thicknesses[0]):
        return first, second
    if min(width - left - right, height - top - bottom) < MIN_PANEL:
        return first, second
    return tuple(Box(b.x0 + left, b.y0 + top, b.x1 - right, b.y1 - bottom)
                 for b in (first, second))


def auto_boxes(image: np.ndarray) -> tuple[Box, Box]:
    if image.ndim == 3 and image.shape[2] == 4 and np.any(image[:, :, 3] != 255):
        raise CropError("Transparent pixels require manual crop coordinates")
    colors = image[:, :, None] if image.ndim == 2 else image[:, :, :3]
    accepted = set()
    for first, second in candidate_boxes(colors.astype(np.int16)):
        if first.size != second.size:
            continue
        if similar_enough(first.extract(image), second.extract(image)):
            accepted.add(trim_matching_frame(image, first, second))
    if len(accepted) != 1:
        detail = "Multiple plausible separators" if accepted else "No unambiguous equal-size panels"
        raise CropError(f"{detail}; inspect the source and supply both manual crop boxes")
    return accepted.pop()


def alignment_check(a: np.ndarray, b: np.ndarray) -> tuple[list[str], list[dict]]:
    a, b = gray_crop(a), gray_crop(b)
    height, width = a.shape
    regions = {"whole": np.s_[:, :]}
    if min(height, width) >= 64:
        regions.update({
            "top_left": np.s_[:height // 2, :width // 2],
            "top_right": np.s_[:height // 2, width // 2:],
            "bottom_left": np.s_[height // 2:, :width // 2],
            "bottom_right": np.s_[height // 2:, width // 2:],
        })
    signals = []
    for name, region in regions.items():
        dx, dy, response = translation_signal(a[region], b[region])
        signals.append({"region": name, "dx": dx, "dy": dy, "response": response})
    whole = signals[0]
    shifted = [s for s in signals[1:] if s["response"] >= 0.35
               and max(abs(s["dx"]), abs(s["dy"])) >= 1.5]
    if (whole["response"] >= 0.25 and max(abs(whole["dx"]), abs(whole["dy"])) >= 1.5
            or len(shifted) >= 2):
        return ["Possible misalignment. Inspect the preview and send the unchanged pair to Naz."], signals
    if whole["response"] < 0.25:
        return ["Alignment could not be verified from shared edges. Inspect the preview."], signals
    return [], signals


def read_source(path: Path) -> np.ndarray:
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    if image is None or image.dtype != np.uint8:
        raise CropError("Expected a decodable 8-bit image")
    return image


def save_preview(path: Path, image: np.ndarray, boxes: tuple[Box, Box]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    def display(axis, pixels, title):
        if pixels.ndim == 3:
            order = [2, 1, 0, 3] if pixels.shape[2] == 4 else [2, 1, 0]
            pixels = pixels[:, :, order]
        axis.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                    extent=(0, pixels.shape[1], pixels.shape[0], 0))
        axis.set_title(title)

    figure = Figure(figsize=(12, 5), layout="constrained")
    FigureCanvasAgg(figure)
    source_axis, *crop_axes = figure.subplots(1, 3)
    display(source_axis, image, "Source and crop boundaries")
    for index, (box, axis, color) in enumerate(zip(boxes, crop_axes, ("lime", "magenta"))):
        width, height = box.size
        source_axis.add_patch(Rectangle((box.x0, box.y0), width, height, fill=False,
                                        linewidth=1.5, edgecolor=color))
        display(axis, box.extract(image), f"{'AB'[index]}  ·  {width} × {height} px")
        axis.set_axis_off()
    figure.savefig(path, dpi=130)


def prepare(
    source: Path, destination: Path, manual: tuple[Box, Box] | None = None,
) -> list[str]:
    """Validate and export a pair as a unit, leaving its original file untouched."""
    image = read_source(source)
    boxes = auto_boxes(image) if manual is None else manual
    validate_boxes(*boxes, image.shape)
    a, b = (box.extract(image) for box in boxes)
    warnings, signals = alignment_check(a, b)
    width, height = boxes[0].size
    report = {
        "source": source.name, "method": "automatic" if manual is None else "manual",
        "coordinates": {label: [box.x0, box.y0, box.x1, box.y1]
                        for label, box in zip("AB", boxes)},
        "width": width, "height": height,
        "warnings": warnings, "alignment_signals": signals,
    }
    if destination.exists():
        raise CropError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".split-", dir=destination.parent) as scratch:
        staged = Path(scratch) / "pair"
        staged.mkdir()
        for label, pixels in zip("ab", (a, b)):
            ok, png = cv2.imencode(".png", pixels)
            if not ok:
                raise CropError(f"Could not encode panel {label.upper()}")
            (staged / f"image_{label}.png").write_bytes(png.tobytes())
        save_preview(staged / "preview.png", image, boxes)
        (staged / "crop.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        staged.rename(destination)
    return warnings


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="One filename in data/raw. Default: process the folder")
    for label in ("a", "b"):
        parser.add_argument(f"--crop-{label}", type=int, nargs=4,
                            metavar=("X0", "Y0", "X1", "Y1"),
                            help="Zero-based crop bounds, with right and bottom excluded")
    args = parser.parse_args()
    if (args.crop_a or args.crop_b) and not (args.file and args.crop_a and args.crop_b):
        parser.error("Manual crops require --file, --crop-a and --crop-b")
    manual = (Box(*args.crop_a), Box(*args.crop_b)) if args.crop_a else None

    raw = root / "data" / "raw"
    output = root / "data" / "pairs"
    if args.file and Path(args.file).name != args.file:
        parser.error("--file must be a filename inside data/raw")
    sources = [raw / args.file] if args.file else sorted(
        p for p in raw.glob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not sources:
        parser.exit(1, f"No puzzle images found in {raw}\n")
    stem_counts = {}
    for path in raw.glob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.stem.casefold()
            stem_counts[key] = stem_counts.get(key, 0) + 1
    failures = 0
    for source in sources:
        target = output / source.stem
        try:
            if stem_counts.get(source.stem.casefold(), 0) > 1:
                raise CropError("Multiple source files share this filename stem; use distinct names")
            if target.exists() and args.file is None:
                print(f"SKIPPED {source.name}: output already exists")
                continue
            warnings = prepare(source, target, manual)
        except (CropError, OSError, cv2.error) as error:
            failures += 1
            print(f"REJECTED {source.name}: {error}")
            continue
        print(f"SAVED {source.name}: {target}")
        for warning in warnings:
            print(f"WARNING {source.name}: {warning}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
