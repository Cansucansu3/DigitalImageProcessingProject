"""Shared preprocessing and selected difference detection pipeline."""
from .pipeline import run_batch, run_pair, run_paths, save_result

__all__ = ["run_batch", "run_pair", "run_paths", "save_result"]
