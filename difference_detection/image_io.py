"""Image loading that supports non-ASCII paths on Windows."""
from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = Path(path).read_bytes()
    if not data:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot decode image file: {path}")
    return image

