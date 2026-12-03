"""Region Processing module (Sümeyra): binary difference mask -> game regions."""
from .region_processor import extract_regions, process_difference_mask, find_clicked_region

__all__ = ["extract_regions", "process_difference_mask", "find_clicked_region"]
