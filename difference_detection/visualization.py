"""Save lossless debugging artifacts and optionally render a contact sheet."""
import json
from pathlib import Path

import cv2
import numpy as np

from .result import DifferenceResult


def save_debug(
    image_a: np.ndarray, image_b: np.ndarray, result: DifferenceResult, output_dir: str | Path,
    *, baseline_masks: dict[str, np.ndarray] | None = None, figure: bool = True,
    show: bool = False, save_maps: bool = True,
) -> None:
    """Export masks, diagnostics and evidence with fixed display ranges."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    maps = dict(result.feature_maps)
    maps.update({f"ssim_{window}": values for window, values in result.ssim_maps.items()})
    maps["combined"] = result.combined_map
    thresholds = {}
    for name, value in result.thresholds.items():
        if isinstance(value, np.ndarray):
            maps[f"threshold_{name}"] = value
            thresholds[name] = {"min": float(value.min()), "max": float(value.max()),
                                "mean": float(value.mean())}
        else:
            thresholds[name] = float(value) if isinstance(value, np.generic) else value
    if save_maps:
        for name, values in maps.items():
            np.save(directory / f"{name}.npy", values, allow_pickle=False)
    masks = {"strong_mask": result.strong_mask, "weak_mask": result.weak_mask,
             "binary_mask": result.binary_mask}
    masks.update({f"baseline_{name}": mask for name, mask in (baseline_masks or {}).items()})
    overlay = image_a.copy()
    selected = result.binary_mask != 0
    overlay[selected] = np.rint(0.5 * image_a[selected] + (0, 0, 127.5)).astype(np.uint8)
    for name, values in {**masks, "overlay": overlay}.items():
        success, encoded = cv2.imencode(".png", values)
        if not success:
            raise OSError(f"Could not encode {name}")
        (directory / f"{name}.png").write_bytes(encoded.tobytes())
    (directory / "diagnostics.json").write_text(
        json.dumps({**result.diagnostics, "thresholds": thresholds}, indent=2), encoding="utf-8"
    )
    if not figure and not show:
        return
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = {
        "Image A": cv2.cvtColor(image_a, cv2.COLOR_BGR2RGB),
        "Image B": cv2.cvtColor(image_b, cv2.COLOR_BGR2RGB),
        **maps, **masks, "Overlay on A": cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
    }
    columns = 4
    rows = (len(panels) + columns - 1) // columns
    sheet, axes = plt.subplots(rows, columns, figsize=(14, 3.2 * rows), layout="constrained")
    try:
        for axis in axes.flat:
            axis.axis("off")
        for axis, (name, values) in zip(axes.flat, panels.items()):
            axis.set_title(name.replace("_", " "))
            axis.imshow(values, cmap="gray" if name in masks else "magma", vmin=0,
                        vmax=255 if name in masks else 1, interpolation="nearest")
        if figure:
            sheet.savefig(directory / "debug.png", dpi=140)
        if show:
            plt.show()
    finally:
        plt.close(sheet)

