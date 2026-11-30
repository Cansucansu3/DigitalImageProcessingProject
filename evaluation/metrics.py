"""Pixel-level metrics for explicitly annotated image pairs."""
import numpy as np


def pixel_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Compare nonempty 2D binary masks, accepting bool, 0/1 and 0/255."""
    if prediction.ndim != 2 or prediction.shape != truth.shape or not truth.size:
        raise ValueError("Prediction and ground truth must have matching nonempty 2D shapes")
    if any(not (np.all(np.isin(mask, (0, 1))) or np.all(np.isin(mask, (0, 255))))
           for mask in (prediction, truth)):
        raise ValueError("Masks must use binary bool, 0/1 or 0/255 encoding")
    p, t = prediction != 0, truth != 0
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    tn = int(np.count_nonzero(~p & ~t))
    return {
        "precision": tp / (tp + fp) if tp + fp else float(fn == 0),
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
    }

