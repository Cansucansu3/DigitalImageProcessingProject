import numpy as np
import pytest

from evaluation.ablation import comparison_configs
from evaluation.metrics import pixel_metrics
from evaluation.optimize import optimize


def test_pixel_metrics_with_one_of_each_outcome():
    prediction = np.array([[255, 255], [0, 0]])
    truth = np.array([[1, 0], [1, 0]])
    assert pixel_metrics(prediction, truth) == {
        "precision": 0.5, "recall": 0.5, "f1": 0.5, "iou": 1 / 3,
        "false_positive_rate": 0.5, "false_negative_rate": 0.5,
    }


def test_empty_positive_classes_and_invalid_annotation():
    empty = np.zeros((2, 2))
    positive = np.ones_like(empty)
    assert pixel_metrics(empty, empty)["iou"] == 1
    assert pixel_metrics(empty, positive)["precision"] == 0
    assert pixel_metrics(empty, positive)["false_negative_rate"] == 1
    assert pixel_metrics(positive, empty)["recall"] == 1
    assert pixel_metrics(positive, empty)["false_positive_rate"] == 1
    with pytest.raises(ValueError, match="binary"):
        pixel_metrics(empty, np.full_like(empty, 2))


def test_default_comparison_matrix_and_optimization_guard():
    configs = comparison_configs()
    assert len(configs) == 13
    assert configs["without_lab"].feature_weights[0] == 0
    assert configs["ssim_only_window_3"].ssim_windows == (3,)
    with pytest.raises(ValueError, match="validation"):
        optimize([])

