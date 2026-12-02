"""Named-region recall and optional proposal evaluation, separate from detection."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .metrics import _binary


def _valid(mask, ignore):
    if mask.shape != ignore.shape:
        raise ValueError("Region/proposal mask must match Image A")
    return _binary(mask) & ~_binary(ignore)


def region_recall(prediction, regions, ignore, *, fraction=0.10, minimum_pixels=1):
    """A hit covers at least the specified fraction and pixel count of the valid region."""
    if not 0 < fraction <= 1 or type(minimum_pixels) is not int or minimum_pixels < 1:
        raise ValueError("Require a coverage fraction in (0, 1] and positive integer pixel count")
    prediction = _valid(prediction, ignore)
    missed, ignored, hits = [], [], 0
    for name, mask in regions.items():
        region = _valid(mask, ignore)
        size = np.count_nonzero(region)
        if not size:
            ignored.append(name)
            continue
        overlap = np.count_nonzero(region & prediction)
        if overlap >= minimum_pixels and overlap / size >= fraction:
            hits += 1
        else:
            missed.append(name)
    total = hits + len(missed)
    return {"genuine_regions": total, "detected_regions": hits, "missed_regions": missed,
            "fully_ignored_regions": ignored, "region_recall": hits / total if total else None}


def false_positive_regions(prediction, truth, ignore, *, fraction=0.10):
    """Count 8-connected prediction fragments with insufficient valid truth support."""
    if not 0 < fraction <= 1:
        raise ValueError("Require a support fraction in (0, 1]")
    predicted, actual = _valid(prediction, ignore), _valid(truth, ignore)
    count, labels = cv2.connectedComponents(predicted.astype(np.uint8), connectivity=8)
    sizes = np.bincount(labels[predicted], minlength=count)[1:]
    support = np.bincount(labels[predicted & actual], minlength=count)[1:]
    return {"predicted_regions": count - 1,
            "false_positive_regions": int(np.count_nonzero(support / sizes < fraction))}


def matched_regions(
    prediction, regions, ignore, *, box_ids=(), fraction=.10, visual=False,
    minimum_box_pixels=1, minimum_box_fraction=0.,
):
    """Assign each valid prediction component to at most one reference ID."""
    if not 0 < fraction <= 1:
        raise ValueError("Require a support fraction in (0, 1]")
    if (type(minimum_box_pixels) is not int or minimum_box_pixels < 1
            or not 0 <= minimum_box_fraction <= 1):
        raise ValueError("Box hits require a positive pixel minimum and coverage in [0, 1]")
    predicted = _valid(prediction, ignore)
    count, labels = cv2.connectedComponents(predicted.astype(np.uint8), connectivity=8)
    sizes = np.bincount(labels[predicted], minlength=count)[1:]
    assigned = np.full(count - 1, -1)
    best_overlap = np.zeros(count - 1, dtype=np.int64)
    names, areas, excluded = [], [], []
    for name, mask in sorted(regions.items()):
        region = _valid(mask, ignore)
        area = np.count_nonzero(region)
        if not area:
            excluded.append(name)
            continue
        overlap = np.bincount(labels[predicted & region], minlength=count)[1:]
        better = (overlap >= sizes * fraction) & (overlap > best_overlap)
        assigned[better] = len(names)
        best_overlap[better] = overlap[better]
        names.append(name)
        areas.append(area)
    hits, missed = [], []
    unsupported = assigned == -1
    for index, (name, area) in enumerate(zip(names, areas)):
        matches = assigned == index
        overlap = best_overlap[matches].sum()
        required = (max(minimum_box_pixels, minimum_box_fraction * area)
                    if name in box_ids else fraction * area)
        if overlap >= required:
            hits.append(name)
        else:
            missed.append(name)
            unsupported |= matches
    tp, fn = len(hits), len(missed)
    false_positives = int(np.count_nonzero(unsupported))
    result = {
        "genuine_regions": tp + fn, "detected_regions": tp, "missed_regions": missed,
        "fully_ignored_regions": excluded, "predicted_regions": count - 1,
        "false_positive_regions": false_positives,
        **region_rates(tp, false_positives, fn),
    }
    if visual:
        result["false_positive_pixels"] = np.r_[False, unsupported][labels]
        result["matched_ids"] = hits
    return result


def region_rates(tp, fp, fn):
    return {
        "region_precision": tp / (tp + fp) if tp + fp else float(fn == 0),
        "region_recall": tp / (tp + fn) if tp + fn else None,
        "region_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
    }


def proposal_metrics(proposals, regions, ignore, *, minimum_iou=0.25):
    """Score one-to-one region proposals via maximum matching on valid-pixel IoU edges."""
    if not 0 < minimum_iou <= 1:
        raise ValueError("Proposal IoU cutoff must be in (0, 1]")
    predictions = [valid for mask in proposals if (valid := _valid(mask, ignore)).any()]
    truth = [valid for mask in regions.values() if (valid := _valid(mask, ignore)).any()]
    edges = np.zeros((len(predictions), len(truth)), dtype=bool)
    for i, proposal in enumerate(predictions):
        for j, region in enumerate(truth):
            edges[i, j] = np.count_nonzero(proposal & region) / np.count_nonzero(proposal | region) >= minimum_iou
    hits = int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(edges)) >= 0)) if edges.size else 0
    p, t = len(predictions), len(truth)
    return {"proposal_matches": hits, "proposal_count": p, "proposal_truth_count": t,
            "proposal_precision": hits / p if p else float(t == 0),
            "proposal_recall": hits / t if t else 1.0,
            "proposal_f1": 2 * hits / (p + t) if p + t else 1.0}
