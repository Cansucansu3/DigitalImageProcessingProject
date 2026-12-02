"""Pixel-level metrics for explicitly annotated image pairs."""
import numpy as np


def _binary(mask: np.ndarray) -> np.ndarray:
    if not (np.all(np.isin(mask, (0, 1))) or np.all(np.isin(mask, (0, 255)))):
        raise ValueError("Masks must use binary bool, 0/1 or 0/255 encoding")
    return mask != 0


def error_classes(prediction, truth, ignore=None):
    """Return valid TP, FP, TN, FN and ignored pixel maps."""
    if prediction.ndim != 2 or prediction.shape != truth.shape or not truth.size:
        raise ValueError("Prediction and ground truth must have matching nonempty 2D shapes")
    if ignore is not None and ignore.shape != truth.shape:
        raise ValueError("Ignore mask must match prediction and truth")
    p, t = _binary(prediction), _binary(truth)
    ignored = np.zeros(t.shape, dtype=bool) if ignore is None else _binary(ignore)
    valid = ~ignored
    return p & t & valid, p & ~t & valid, ~p & ~t & valid, ~p & t & valid, ignored


def rates(tp, fp, tn, fn) -> dict[str, float]:
    if tp + fp + tn + fn == 0:
        raise ValueError("No valid pixels to score")
    return {
        "precision": tp / (tp + fp) if tp + fp else float(fn == 0),
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
    }


def scored_pixels(prediction, truth, ignore=None):
    masks = error_classes(prediction, truth, ignore)
    counts = {key: int(np.count_nonzero(value))
              for key, value in zip(("tp", "fp", "tn", "fn", "ignored_pixels"), masks)}
    return {**counts, **rates(*(counts[k] for k in ("tp", "fp", "tn", "fn")))}


def pixel_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Backward-compatible pixel rates on a pair without ignored pixels."""
    tp, fp, tn, fn, _ = error_classes(prediction, truth)
    return rates(*(int(np.count_nonzero(mask)) for mask in (tp, fp, tn, fn)))
