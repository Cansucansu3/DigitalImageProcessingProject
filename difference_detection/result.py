"""Result passed to downstream region processing."""
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DifferenceResult:
    binary_mask: np.ndarray
    combined_map: np.ndarray
    feature_maps: dict[str, np.ndarray]
    strong_mask: np.ndarray
    weak_mask: np.ndarray
    thresholds: dict[str, float | str | np.ndarray]
    diagnostics: dict[str, Any]
    ssim_maps: dict[int, np.ndarray]

