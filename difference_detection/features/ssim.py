"""Full-resolution uniform-window SSIM with reflected boundaries."""
import numpy as np

from ..normalization import box_mean


def ssim_difference(a: np.ndarray, b: np.ndarray, window: int) -> np.ndarray:
    """Return half the distance from unit similarity for grayscale in [0, 1]."""
    # Double precision prevents cancellation of small variances near white.
    a, b = a.astype(np.float64), b.astype(np.float64)
    mean_a, mean_b = box_mean(a, window), box_mean(b, window)
    var_a = np.maximum(box_mean(a * a, window) - mean_a**2, 0)
    var_b = np.maximum(box_mean(b * b, window) - mean_b**2, 0)
    covariance = box_mean(a * b, window) - mean_a * mean_b
    c1, c2 = 0.01**2, 0.03**2
    similarity = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)
                  / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2)))
    result = ((1 - np.clip(similarity, -1, 1)) * 0.5).astype(np.float32)
    result[result < 1e-10] = 0
    return result


def combine_scales(maps: dict[int, np.ndarray], weights: tuple[float, ...]) -> np.ndarray:
    """Gate broader-scale evidence with the finest active scale."""
    active = sorted((window, weight) for window, weight in zip(maps, weights) if weight > 0)
    anchor = maps[active[0][0]]
    total_weight = sum(weight for _, weight in active)
    return sum((weight / total_weight) * np.minimum(maps[window], 2 * anchor)
               for window, weight in active)

