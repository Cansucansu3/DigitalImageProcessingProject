"""Central configuration for the provisional detector."""
from dataclasses import dataclass
from math import isfinite

FEATURES = ("lab", "ssim", "gradient", "local_normalized")


@dataclass(frozen=True)
class DifferenceConfig:
    lab_weights: tuple[float, float, float] = (0.48, 1.0, 1.0)
    ssim_windows: tuple[int, ...] = (3, 7, 15)
    ssim_weights: tuple[float, ...] = (0.60, 0.30, 0.10)
    gradient_tolerance: int = 0
    gradient_match_discount: float = 0.65
    local_window: int = 15
    local_std_floor: float = 0.035
    feature_floors: tuple[float, ...] = (1.8, 0.015, 0.045, 0.30)
    feature_scales: tuple[float, ...] = (18.0, 0.27, 0.48, 2.8)
    feature_weights: tuple[float, ...] = (0.40, 0.25, 0.18, 0.17)
    fusion: str = "hybrid"
    hybrid_max_fraction: float = 0.60
    threshold_method: str = "hysteresis"
    hysteresis_basis: str = "mad"
    minimum_threshold: float = 0.23
    mad_multiplier: float = 4.5
    mad_epsilon: float = 1e-6
    threshold_window: int = 31
    local_multiplier: float = 1.5
    local_max_increase: float = 0.12
    hysteresis_low_ratio: float = 0.62
    connectivity: int = 8

    def __post_init__(self) -> None:
        for name in ("lab_weights", "ssim_windows", "ssim_weights", "feature_floors",
                     "feature_scales", "feature_weights"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        vectors = (
            ("lab_weights", 3, True), ("ssim_weights", len(self.ssim_windows), True),
            ("feature_weights", 4, True), ("feature_floors", 4, False),
            ("feature_scales", 4, False),
        )
        for name, length, positive_sum in vectors:
            values = getattr(self, name)
            if (len(values) != length or any(not isfinite(v) or v < 0 for v in values)
                    or (positive_sum and (not isfinite(sum(values)) or sum(values) <= 0))):
                raise ValueError(f"Invalid {name}: expected {length} finite nonnegative values"
                                 + (" with positive sum" if positive_sum else ""))
        if any(high <= low for low, high in zip(self.feature_floors, self.feature_scales)):
            raise ValueError("Each feature scale must exceed its noise floor")
        if not self.ssim_windows or len(set(self.ssim_windows)) != len(self.ssim_windows):
            raise ValueError("SSIM windows must be nonempty and distinct")
        for window in (*self.ssim_windows, self.local_window, self.threshold_window):
            if type(window) is not int or window < 3 or window % 2 == 0:
                raise ValueError("Window sizes must be odd integers of at least 3")
        if self.fusion not in ("mean", "max", "hybrid"):
            raise ValueError("fusion must be mean, max, or hybrid")
        if self.threshold_method not in ("otsu", "mad", "local", "hysteresis"):
            raise ValueError("threshold_method must be otsu, mad, local, or hysteresis")
        if self.hysteresis_basis not in ("otsu", "mad", "local"):
            raise ValueError("hysteresis_basis must be otsu, mad, or local")
        if type(self.gradient_tolerance) is not int or not 0 <= self.gradient_tolerance <= 2:
            raise ValueError("gradient_tolerance must be a pixel radius from 0 to 2")
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        for name in ("hybrid_max_fraction", "gradient_match_discount", "local_max_increase"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("minimum_threshold", "hysteresis_low_ratio", "local_std_floor", "mad_epsilon"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        for name in ("mad_multiplier", "local_multiplier"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

