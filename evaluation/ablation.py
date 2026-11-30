"""Controlled comparisons using one reference configuration."""
from dataclasses import replace

from difference_detection.config import DifferenceConfig, FEATURES


def comparison_configs(reference: DifferenceConfig | None = None) -> dict[str, DifferenceConfig]:
    reference = reference or DifferenceConfig()
    configs = {"reference": reference}
    active = [index for index, weight in enumerate(reference.feature_weights) if weight > 0]
    if len(active) > 1:
        for index in active:
            weights = tuple(0.0 if i == index else w for i, w in enumerate(reference.feature_weights))
            configs[f"without_{FEATURES[index]}"] = replace(reference, feature_weights=weights)
    for window, weight in zip(reference.ssim_windows, reference.ssim_weights):
        if weight > 0:
            configs[f"ssim_only_window_{window}"] = replace(
                reference, ssim_windows=(window,), ssim_weights=(1.0,)
            )
    for strategy in ("mean", "max", "hybrid"):
        if strategy != reference.fusion:
            configs[f"fusion_{strategy}"] = replace(reference, fusion=strategy)
    for method in ("otsu", "mad", "local", "hysteresis"):
        if method != reference.threshold_method:
            configs[f"threshold_{method}"] = replace(reference, threshold_method=method)
    return configs

