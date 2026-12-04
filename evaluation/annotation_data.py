"""Ground truth storage and coordinate handling shared by the GUI and evaluator."""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from difference_detection.image_io import read_image
from .simple_detection import PAIRS, ROOT, encode_png


@dataclass(frozen=True)
class Case:
    name: str
    inputs: Path
    output: Path
    control: bool = False
    integrated: bool = False

    @property
    def paths(self):
        if self.integrated:
            return self.inputs / "preprocessed_a.png", self.inputs / "preprocessed_b.png"
        return (self.inputs / "image_a.png",
                self.inputs / ("image_a.png" if self.control else "image_b.png"))

    def images(self):
        a, b = map(read_image, self.paths)
        if a.shape != b.shape:
            raise ValueError(f"{self.name}: expected equal-size images in Image A coordinates")
        return a, b

    @property
    def validity(self):
        return self.inputs / "valid_overlap.png"

    def valid_mask(self, shape):
        if self.integrated or self.validity.is_file():
            return strict_mask(self.validity, shape) == 255
        return np.ones(shape, dtype=bool)

    def reference_hashes(self):
        files = (*self.paths, self.validity) if self.integrated or self.validity.is_file() else self.paths
        return [fingerprint(p) for p in files]


def dataset(split, root=ROOT):
    if split == "development":
        return [Case(name, root / "outputs/sumeyra_handoff_v2" / name,
                     root / "data/annotations" / name, name.endswith("-identical"), integrated=True)
                for name in PAIRS]
    if split != "independent":
        raise ValueError(f"Unknown data split: {split}")
    base = root / "data/independent_test"
    cases = []
    for path in sorted((base / "pairs").glob("*")):
        if not path.is_dir() or path.name.startswith("."):
            continue
        metadata_path = path / "preprocessing.json"
        if not metadata_path.is_file():
            raise ValueError(f"{path.name}: missing preprocessing snapshot. Re-save the original pair.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        case = Case(path.name, path, base / "annotations" / path.name, integrated=True)
        a, _ = case.images()
        if (metadata.get("schema_version") != 1 or metadata.get("coordinate_frame") != "image_a"
                or metadata.get("shape") != list(a.shape)):
            raise ValueError(f"{path.name}: invalid preprocessing metadata")
        case.valid_mask(a.shape[:2])
        for name in ("image_a.png", "image_b.png"):
            if fingerprint(path / name) != metadata.get("raw_sha256", {}).get(name):
                raise ValueError(f"{path.name}: {name} differs from the preprocessing input")
        cases.append(case)
    return cases


def next_region_id(actions):
    """Allocate a new numeric ID, including annotations saved with legacy IDs."""
    numbers = []
    for action in actions:
        prefix, separator, suffix = action.get("region", "").strip().rpartition("-")
        if action.get("layer") == "difference" and prefix == "difference" and separator and suffix.isdecimal():
            numbers.append(int(suffix))
    return f"difference-{max(numbers, default=0) + 1:02d}"


def source_point(x, y, left, top, display_width, display_height, width, height, *, clamp=False):
    """Map screen coordinates using the actual rounded display size."""
    ix = floor((x - left + .5) * width / display_width)
    iy = floor((y - top + .5) * height / display_height)
    if clamp:
        return min(max(ix, 0), width - 1), min(max(iy, 0), height - 1)
    if 0 <= ix < width and 0 <= iy < height:
        return ix, iy
    return None


def strict_mask(path, shape):
    values = read_image(path, cv2.IMREAD_UNCHANGED)
    if values.shape != shape or values.dtype != np.uint8 or not np.isin(values, (0, 255)).all():
        raise ValueError(f"Expected a single-channel uint8 0/255 mask of shape {shape}: {path}")
    return values


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


@dataclass
class Annotation:
    shape: tuple[int, int]
    actions: list[dict] = field(default_factory=list)
    status: str = "in_progress"

    @property
    def box_ids(self):
        return {action["region"].strip() for action in self.actions
                if action["kind"] == "box" and action["layer"] == "difference"}

    def masks(self, *, include_boxes=False):
        """Replay original-pixel drawing commands and return truth, ignore, and region masks."""
        regions = {}
        ignore = np.zeros(self.shape, np.uint8)
        h, w = self.shape
        for action in self.actions:
            layer, kind = action["layer"], action["kind"]
            points = np.asarray(action["points"])
            if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
                    or not np.issubdtype(points.dtype, np.integer)
                    or (points < 0).any() or (points >= (w, h)).any()):
                raise ValueError("Invalid action points in Image A coordinates")
            if layer == "difference":
                region = action["region"].strip()
                if not region:
                    raise ValueError("Difference actions require a region identifier")
                if region not in regions:
                    regions[region] = np.zeros(self.shape, np.uint8)
                mask = regions[region]
            elif layer == "ignore":
                mask = ignore
            else:
                raise ValueError(f"Unknown annotation layer: {layer}")
            points = points.astype(np.int32)
            if kind == "box" and len(points) == 2:
                if include_boxes or layer == "ignore":
                    low, high = points.min(axis=0), points.max(axis=0)
                    cv2.rectangle(mask, tuple(low), tuple(high), 255, -1)
            elif kind == "polygon" and len(points) >= 3:
                cv2.fillPoly(mask, [points], 255)
            elif kind in ("brush", "eraser"):
                radius = action["radius"]
                if type(radius) is not int or not 1 <= radius <= 100:
                    raise ValueError("Brush radius must be 1 to 100 source pixels")
                value = 255 if kind == "brush" else 0
                cv2.circle(mask, tuple(points[0]), radius, value, -1)
                for a, b in zip(points, points[1:]):
                    cv2.line(mask, tuple(a), tuple(b), value, 2 * radius)
                    cv2.circle(mask, tuple(b), radius, value, -1)
            else:
                raise ValueError(f"Invalid annotation action: {kind}")
        truth = np.zeros(self.shape, np.uint8)
        regions = {name: mask for name, mask in regions.items() if mask.any()}
        for mask in regions.values():
            np.bitwise_or(truth, mask, out=truth)
        return truth, ignore, regions


def save(case, annotation, status="in_progress"):
    a, b = case.images()
    if a.shape[:2] != annotation.shape:
        raise ValueError("Annotation dimensions do not match Image A")
    if status not in ("in_progress", "complete", "verified_control"):
        raise ValueError(f"Unknown annotation status: {status}")
    if case.control != (status == "verified_control"):
        raise ValueError("Verified control status is reserved for the identical pair")
    truth, ignore, _ = annotation.masks()
    _, _, regions = annotation.masks(include_boxes=True)
    valid = case.valid_mask(annotation.shape)
    if not valid.any():
        raise ValueError("The annotation reference has no valid overlap")
    if case.control and (annotation.actions or not np.array_equal(a, b)):
        raise ValueError("The identical control must have identical inputs and no annotations")
    case.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 2, "pair_id": case.name, "width": a.shape[1], "height": a.shape[0],
        "reference": "image_a", "coordinates": "zero-based integer (x,y) in original Image A",
        "status": status, "reference_sha256": case.reference_hashes(),
        "actions": annotation.actions, "region_ids": sorted(regions),
        "pixel_metrics_eligible": not annotation.box_ids,
    }
    # Write both PNGs, including an empty ignore mask, then publish the metadata.
    # Hashes let readers reject an interrupted save rather than score mismatched files.
    with TemporaryDirectory(prefix=".annotation-", dir=case.output) as temporary:
        staging = Path(temporary)
        for name, mask in (("ground_truth.png", truth), ("ignore.png", ignore)):
            encode_png(staging / name, mask)
        payload["mask_sha256"] = {name: fingerprint(staging / name)
                                  for name in ("ground_truth.png", "ignore.png")}
        (staging / "annotation.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for name in ("ground_truth.png", "ignore.png", "annotation.json"):
            (staging / name).replace(case.output / name)
    annotation.status = status


def load(case, shape):
    metadata = case.output / "annotation.json"
    if not metadata.exists():
        if any((case.output / name).exists() for name in ("ground_truth.png", "ignore.png")):
            raise ValueError(f"{case.name}: annotation export has no metadata")
        return Annotation(shape)
    data = json.loads(metadata.read_text(encoding="utf-8-sig"))
    if (data["schema"] != 2 or data["pair_id"] != case.name or data["reference"] != "image_a"
            or (data["height"], data["width"]) != shape
            or data["reference_sha256"] != case.reference_hashes()):
        raise ValueError(f"{case.name}: annotation does not match the current Image A reference")
    status = data["status"]
    allowed = ("verified_control",) if case.control else ("in_progress", "complete")
    if status not in allowed:
        raise ValueError(f"{case.name}: invalid annotation status")
    annotation = Annotation(shape, data["actions"], status)
    truth, ignore, _ = annotation.masks()
    _, _, regions = annotation.masks(include_boxes=True)
    if case.control and (annotation.actions or not np.array_equal(*case.images())):
        raise ValueError(f"{case.name}: invalid identical control")
    if sorted(regions) != sorted(data["region_ids"]):
        raise ValueError(f"{case.name}: region identifiers do not match drawing actions")
    for name, expected in (("ground_truth.png", truth), ("ignore.png", ignore)):
        path = case.output / name
        if (fingerprint(path) != data["mask_sha256"][name]
                or not np.array_equal(strict_mask(path, shape), expected)):
            raise ValueError(f"{case.name}: {name} does not match saved annotation coordinates")
    return annotation
