"""Classical visual evidence and deterministic hint progression for gameplay."""

from dataclasses import dataclass, replace
from enum import Enum

import cv2
import numpy as np


class Change(str, Enum):
    POSITION_CHANGE = "possible position change"
    COLOR_CHANGE = "color change"
    STRUCTURAL_CHANGE = "change in shape or structure"
    BRIGHTNESS_CHANGE = "brightness change"
    GENERAL_DIFFERENCE = "visual difference"


@dataclass(frozen=True)
class Evidence:
    pixels: int
    chroma: float = 0
    lightness: float = 0
    signed_lightness: float = 0
    direction_agreement: float = 0
    edge_density_a: float = 0
    edge_density_b: float = 0
    edge_mismatch: float = 0
    edge_pixels: int = 0


@dataclass(frozen=True)
class HintFeatures:
    location: str
    size: str
    relative_area: float
    change: Change
    evidence: Evidence
    outlines: tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True)
class HintPolicy:
    costs: tuple[int, ...]
    allowance: int


HINT_POLICIES = {
    "easy": HintPolicy((10, 20, 40), 5),
    "medium": HintPolicy((20, 35, 60), 4),
    "hard": HintPolicy((30, 50), 3),
}


@dataclass(frozen=True)
class HintState:
    active: int | None = None
    stages: tuple[tuple[int, int], ...] = ()

    def stage(self, target):
        return dict(self.stages).get(target, 0)

    @property
    def used(self):
        return sum(stage for _, stage in self.stages)


def spatial_location(boxes, shape):
    """Use occupied center cells, with broader labels for separated sites."""
    h, w = shape[:2]
    rows = {min(2, int(3 * (y + bh / 2) / h)) for _, y, _, bh in boxes}
    cols = {min(2, int(3 * (x + bw / 2) / w)) for x, _, bw, _ in boxes}
    if len(rows) == len(cols) == 1:
        return (
            ("top-left area", "top-center area", "top-right area"),
            ("middle-left area", "center", "middle-right area"),
            ("bottom-left area", "bottom-center area", "bottom-right area"),
        )[next(iter(rows))][next(iter(cols))]
    if len(rows) == 1:
        return ("top band", "middle band", "bottom band")[next(iter(rows))]
    if len(cols) == 1:
        return ("left side", "central column", "right side")[next(iter(cols))]
    return "multiple areas of the images"


def size_category(fraction):
    return ("very small" if fraction < .001 else "small" if fraction < .005
            else "medium-sized" if fraction <= .02 else "large")


def classify(evidence, displacement=False):
    if evidence.pixels < 16:
        return Change.GENERAL_DIFFERENCE
    if displacement:
        return Change.POSITION_CHANGE
    e = evidence
    strong_edges = e.edge_pixels >= 12 and e.edge_mismatch >= .48
    quiet_edges = e.edge_pixels < 12 or e.edge_mismatch <= .32
    if quiet_edges and e.chroma >= 12 and e.chroma >= 1.5 * e.lightness:
        return Change.COLOR_CHANGE
    if strong_edges:
        return Change.STRUCTURAL_CHANGE
    if (quiet_edges and e.lightness >= 12 and e.lightness >= 1.5 * e.chroma
            and e.direction_agreement >= .8):
        return Change.BRIGHTNESS_CHANGE
    return Change.GENERAL_DIFFERENCE


def analyze_evidence(delta, support, edge_a, edge_b, safe):
    """Measure changed pixels and compare nearby edge evidence symmetrically."""
    count = int(np.count_nonzero(support))
    if not count:
        return Evidence(0)
    pixels = delta[support]
    dl = pixels[:, 0]
    # One-pixel correspondence tolerance, two-pixel context around change support.
    kernel = np.ones((3, 3), np.uint8)
    context = cv2.dilate(support.astype(np.uint8), kernel, iterations=2).astype(bool) & safe
    a = edge_a & context
    b = edge_b & context
    # Correspondence can lie just outside the measurement area.
    near_a = cv2.dilate((edge_a & safe).astype(np.uint8), kernel).astype(bool)
    near_b = cv2.dilate((edge_b & safe).astype(np.uint8), kernel).astype(bool)
    edges = int(a.sum() + b.sum())
    coverage = max(1, int(context.sum()))
    return Evidence(
        pixels=count, chroma=float(np.median(np.hypot(pixels[:, 1], pixels[:, 2]))),
        lightness=float(np.median(np.abs(dl))), signed_lightness=float(np.median(dl)),
        direction_agreement=float(max(np.mean(dl > 0), np.mean(dl < 0))),
        edge_density_a=float(a.sum() / coverage), edge_density_b=float(b.sum() / coverage),
        edge_mismatch=float(((a & ~near_b).sum() + (b & ~near_a).sum()) / max(1, edges)),
        edge_pixels=edges,
    )


def broad_outline(box, shape):
    """Return a padded, clipped rectangle in normalized Image A coordinates."""
    h, w = shape[:2]
    x, y, bw, bh = box
    pad_x, pad_y = max(.08 * w, .4 * bw), max(.08 * h, .4 * bh)
    left, top = max(0, x - pad_x), max(0, y - pad_y)
    right, bottom = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
    return left / w, top / h, (right - left) / w, (bottom - top) / h


def extract_hint_features(result):
    """Read the normalized game outputs. No modification of images or masks."""
    a, b = result["image_a"], result["image_b"]
    valid = np.asarray(result["valid_overlap"], dtype=bool)
    changed = (result["binary_mask"] != 0) & valid
    groups = {}
    for box, target in zip(result["boxes"], result["target_ids"], strict=True):
        groups.setdefault(target, []).append(box)
    if not groups:
        return {}

    labs = tuple(cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
                 for image in (a, b))
    delta = labs[1] - labs[0]
    # Full-image Canny avoids crop borders. Exclude a three-pixel band around
    # invalid warp support before measuring or matching edges.
    edges = tuple(cv2.Canny(np.rint(lab[:, :, 0] * 2.55).astype(np.uint8),
                            40, 100, L2gradient=True) != 0 for lab in labs)
    safe = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    features = {}
    for target, boxes in groups.items():
        x0 = max(0, min(x for x, _, _, _ in boxes) - 4)
        y0 = max(0, min(y for _, y, _, _ in boxes) - 4)
        x1 = min(a.shape[1], max(x + w for x, _, w, _ in boxes) + 4)
        y1 = min(a.shape[0], max(y + h for _, y, _, h in boxes) + 4)
        roi = np.s_[y0:y1, x0:x1]
        support = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for x, y, w, h in boxes:
            support[y - y0:y - y0 + h, x - x0:x - x0 + w] = changed[y:y + h, x:x + w]
        evidence = analyze_evidence(delta[roi], support, edges[0][roi], edges[1][roi], safe[roi])
        fraction = evidence.pixels / valid.size
        # The current target-ID producer shares an ID only for an accepted
        # reciprocal correspondence. Box adjacency alone is never used here.
        features[target] = HintFeatures(spatial_location(boxes, a.shape), size_category(fraction),
                                        fraction, classify(evidence, displacement=len(boxes) == 2),
                                        evidence, tuple(broad_outline(box, a.shape) for box in boxes))
    return features


def hint_message(features, stage):
    location = ("across multiple areas of the images" if features.location == "multiple areas of the images"
                else f"in the {features.location}")
    if stage == 1:
        return f"Look {location}."
    size = features.size
    if features.change == Change.POSITION_CHANGE:
        return f"A {size} detail may have changed its position {location}."
    if features.change == Change.BRIGHTNESS_CHANGE:
        direction = "brighter" if features.evidence.signed_lightness > 0 else "darker"
        return f"Look {location} for a {size} detail that appears {direction} in Image B."
    return f"Look for a {size} {features.change.value} {location}."


def next_hint(state, policy, features, found, active, *, move=False):
    """Return (target, stage, status). Select in original region order."""
    if not active:
        return None, 0, "Hints are available during an active round."
    if state.used >= policy.allowance:
        return None, 0, "This round's hint allowance has been used."
    eligible = tuple(target for target in features if target not in found)
    if not eligible:
        return None, 0, "No undiscovered targets remain."
    # Stay on the current target until the player solves it or explicitly moves.
    if state.active in eligible and not move:
        target = state.active
    else:
        target = next((target for target in eligible
                       if target != state.active and state.stage(target) < len(policy.costs)), None)
    if target is None or state.stage(target) >= len(policy.costs):
        return None, 0, "No further hint stage is available for this target."
    return target, state.stage(target) + 1, ""


def request_hint(state, policy, features, found, active, score, *, move=False):
    target, stage, message = next_hint(state, policy, features, found, active, move=move)
    if target is None:
        return state, score, message
    stages = dict(state.stages)
    stages[target] = stage
    updated = replace(state, active=target, stages=tuple(stages.items()))
    return updated, max(0, score - policy.costs[stage - 1]), hint_message(features[target], stage)
