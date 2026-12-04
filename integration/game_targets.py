"""Conservative, appearance-based pairing of gameplay sites after region processing."""

from itertools import combinations
from math import hypot

import cv2
import numpy as np

# Compare native crop proportions first, then match shape and appearance on a
# small common grid. These limits constrain gameplay correspondence only.
_GRID = (24, 24)
_MIN_SIZE_RATIO = 0.55
_MAX_CENTER_DISTANCE_IN_EXTENTS = 3.0
_MIN_SHAPE_DICE = 0.70
_MAX_CROSSED_DELTA_E = 22.0
_MAX_CROSSED_FRACTION = 0.45
_MIN_APPEARANCE_SPREAD = 8.0


def _nearby_comparable(first, second):
    x, y, w, h = first
    u, v, bw, bh = second
    if min(w / bw, bw / w, h / bh, bh / h) < _MIN_SIZE_RATIO:
        return False
    distance = hypot(x + w / 2 - u - bw / 2, y + h / 2 - v - bh / 2)
    return distance <= _MAX_CENTER_DISTANCE_IN_EXTENTS * max(w, h, bw, bh)


def _crop_features(image_a, image_b, mask, box):
    x, y, w, h = box
    crop = np.s_[y:y + h, x:x + w]
    appearance = tuple(
        cv2.resize(cv2.cvtColor(image[crop].astype(np.float32) / 255, cv2.COLOR_BGR2LAB), _GRID)
        for image in (image_a, image_b)
    )
    shape = cv2.resize(mask[crop], _GRID) >= 128
    return (*appearance, shape)


def _swapped_appearance(first, second):
    a, b, shape = first
    for c, d, other in (second, tuple(array[:, ::-1] for array in second)):
        shared = shape & other
        # Compare the change-support silhouettes, not the entire bounding boxes.
        count = np.count_nonzero(shared)
        if not count or 2 * count < _MIN_SHAPE_DICE * (shape.sum() + other.sum()):
            continue
        pa, pb, qa, qb = (image[shared] for image in (a, b, c, d))
        same_site_first = np.linalg.norm(pa - pb, axis=1).mean()
        same_site_second = np.linalg.norm(qa - qb, axis=1).mean()
        crossed = max(np.linalg.norm(pa - qb, axis=1).mean(), np.linalg.norm(pb - qa, axis=1).mean())
        # Require reciprocal improvement and at least one textured matched
        # appearance. Flat color swaps alone are ambiguous.
        appearance_spread = max(
            min(np.linalg.norm(pa.std(axis=0)), np.linalg.norm(qb.std(axis=0))),
            min(np.linalg.norm(pb.std(axis=0)), np.linalg.norm(qa.std(axis=0))),
        )
        if (crossed <= _MAX_CROSSED_DELTA_E
                and crossed <= _MAX_CROSSED_FRACTION * min(same_site_first, same_site_second)
                and appearance_spread >= _MIN_APPEARANCE_SPREAD):
            return True
    return False


def gameplay_target_ids(image_a, image_b, binary_mask, boxes):
    """Map region indices to gameplay IDs without changing any region or mask.

    Pair only reciprocal swaps with a unique plausible counterpart at both ends.
    Every ambiguous site stays independent. Each accepted pair uses its first
    region index as the shared ID, so there is no transitive clustering.
    """
    candidates = [[] for _ in boxes]
    features = {}
    for i, j in combinations(range(len(boxes)), 2):
        if not _nearby_comparable(boxes[i], boxes[j]):
            continue
        for index in (i, j):
            if index not in features:
                features[index] = _crop_features(image_a, image_b, binary_mask, boxes[index])
        if _swapped_appearance(features[i], features[j]):
            candidates[i].append(j)
            candidates[j].append(i)

    ids = list(range(len(boxes)))
    for index, matches in enumerate(candidates):
        if len(matches) == 1 and len(candidates[matches[0]]) == 1:
            ids[index] = min(index, matches[0])
    return tuple(ids)
