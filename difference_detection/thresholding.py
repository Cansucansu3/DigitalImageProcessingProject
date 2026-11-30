"""Global, local and connectivity-based candidate thresholding."""
import numpy as np
from scipy.ndimage import binary_propagation, generate_binary_structure
from skimage.filters import threshold_otsu

from .config import DifferenceConfig
from .normalization import box_mean


def otsu_cutoff(values: np.ndarray, minimum: float) -> float:
    """Calculate Otsu in original units, abstaining on constant maps."""
    if values.min() == values.max():
        return max(minimum, float(values.max()))
    return max(minimum, float(threshold_otsu(values)))


def mad_cutoff(values: np.ndarray, config: DifferenceConfig) -> float:
    return float(_mad_thresholds(values, config)["high"])


def _mad_thresholds(values: np.ndarray, config: DifferenceConfig) -> dict[str, float | str]:
    """Use the usual MAD cutoff when it leaves room for strong evidence."""
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    spread = 1.4826 * mad if mad > config.mad_epsilon else 0.0
    raw = median + config.mad_multiplier * spread
    high = min(1.0, max(config.minimum_threshold, raw))
    details = {"strategy": "mad", "median": median, "raw_mad": mad, "scaled_mad": spread,
               "raw_high": raw, "high": high}
    peak = float(values.max())
    # If the global noise model exhausts the score range, look for an upper
    # tail. Flat, almost flat, and below-floor distributions still abstain.
    if high >= peak and peak > max(config.minimum_threshold, median + config.mad_epsilon):
        q90, q95 = np.quantile(values, (0.90, 0.95), method="higher")
        # A strict comparison excludes quantile ties. This bounds occupancy
        # even when normalization puts many pixels at the same ceiling.
        details.update(strategy="upper_tail", weak_floor=float(q90),
                       high=min(1.0, max(config.minimum_threshold, median + spread, float(q95))),
                       q95=float(q95))
    return details


def apply_threshold(values: np.ndarray, config: DifferenceConfig):
    """Return final, strong and inclusive weak masks, then threshold metadata."""
    hysteresis = config.threshold_method == "hysteresis"
    method = config.hysteresis_basis if hysteresis else config.threshold_method
    high: float | np.ndarray
    mad_details = {}
    if method == "otsu":
        high = otsu_cutoff(values, config.minimum_threshold)
    else:
        mad_details = _mad_thresholds(values, config)
        high = float(mad_details["high"])
        if method == "local":
            # Winsorization and a bounded increment limit self-masking.
            cap = min(1.0, high + config.local_max_increase)
            background = np.minimum(values, high)
            mean = box_mean(background, config.threshold_window)
            variance = np.maximum(box_mean(background**2, config.threshold_window) - mean**2, 0)
            high = np.clip(mean + config.local_multiplier * np.sqrt(variance), high, cap)
    strong = values > high
    low = high
    weak = strong
    final = strong
    if hysteresis:
        low = np.maximum(high * config.hysteresis_low_ratio,
                         max(config.minimum_threshold * config.hysteresis_low_ratio,
                             float(mad_details.get("weak_floor", 0.0))))
        weak = values > low
        structure = generate_binary_structure(2, 1 if config.connectivity == 4 else 2)
        final = binary_propagation(strong, structure=structure, mask=weak) if strong.any() else strong
    masks = tuple(mask.astype(np.uint8) * 255 for mask in (final, strong, weak))
    metadata = {"method": config.threshold_method, "basis": method, "high": high, "low": low}
    metadata.update({name: value for name, value in mad_details.items() if name != "high"})
    return (*masks, metadata)

