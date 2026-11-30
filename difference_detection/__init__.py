"""Classical difference detection for aligned image pairs."""
from .config import DifferenceConfig
from .detector import detect_differences
from .result import DifferenceResult

__all__ = ["DifferenceConfig", "DifferenceResult", "detect_differences"]

