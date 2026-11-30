# -*- coding: utf-8 -*-
"""
CATEGORY AND LEVEL MANAGER
Automatically scans category folders (e.g., easy, medium, hard) and level
subfolders (e.g., level_01 .. level_10+) so new image pairs can be added
without modifying source code.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# Supported image extensions
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_image_pair_in_folder(level_dir: Path) -> Tuple[Path, Path]:
    """
    Return the first two valid image files (sorted alphabetically) inside a level folder.
    """
    images = sorted([
        p for p in level_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if len(images) < 2:
        raise ValueError(f"Folder '{level_dir}' must contain at least 2 image files.")

    return images[0], images[1]


def load_categories_and_levels(root_dir: str = "game_images") -> Dict[str, List[Dict[str, object]]]:
    """
    Scan '<root_dir>/<category>/<level>/' and return a dictionary mapping each
    category name to a list of level metadata dictionaries.
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Root image directory not found: '{root_dir}'")

    catalog: Dict[str, List[Dict[str, object]]] = {}

    # Level 1: Category directories (e.g., easy, medium, hard)
    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue

        category_name = category_dir.name.lower()
        levels: List[Dict[str, object]] = []

        # Level 2: Level directories inside each category (e.g., level_01, level_02, ...)
        for level_dir in sorted(category_dir.iterdir()):
            if not level_dir.is_dir():
                continue

            images = sorted([
                p for p in level_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ])

            # Skip folders that do not yet have at least two images
            if len(images) < 2:
                continue

            levels.append({
                "category": category_name,
                "level_id": level_dir.name,
                "title": level_dir.name.replace("_", " ").title(),
                "image1": images[0],
                "image2": images[1],
            })

        catalog[category_name] = levels

    return catalog


def create_level_folder(category: str, level_name: str, root_dir: str = "game_images") -> Path:
    """
    Create a new category/level folder so new image pairs can be dropped right in.
    """
    target_dir = Path(root_dir) / category.lower() / level_name
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


if __name__ == "__main__":
    # Quick summary of detected categories and level counts
    data = load_categories_and_levels("game_images")
    for cat, level_list in data.items():
        print(f"Category '{cat}': {len(level_list)} level(s) ready.")
        