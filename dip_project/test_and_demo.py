# -*- coding: utf-8 -*-
"""
STANDALONE TEST AND PRESENTATION DEMO SCRIPT
Tests the preprocessing pipeline on:
  1) Two direct image paths:       py test_and_demo.py img1.jpg img2.jpg
  2) A category and level ID:     py test_and_demo.py easy level_01
  3) A synthetic test pair:       py test_and_demo.py

Saves side-by-side comparison images into the 'outputs/' directory.
"""

import os
from pathlib import Path
import sys
from typing import Tuple
import cv2
import numpy as np

if __package__:
    from .image_preprocessing import load_images, preprocess_images, to_grayscale
    from .level_manager import load_categories_and_levels
else:
    from image_preprocessing import load_images, preprocess_images, to_grayscale
    from level_manager import load_categories_and_levels


def generate_synthetic_pair() -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic image pair simulating camera shifts, rotation, scale,
    brightness drop, Gaussian noise, and 4 real differences to spot.
    """
    rng = np.random.default_rng(42)
    h, w = 600, 800

    # Create a textured background so ORB can extract reliable keypoints
    base = rng.integers(90, 160, (h, w, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 3)

    for _ in range(60):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(base, (x, y), int(rng.integers(10, 40)), color, -1)
        else:
            cv2.rectangle(
                base,
                (x, y),
                (x + int(rng.integers(20, 70)), y + int(rng.integers(20, 70))),
                color,
                -1,
            )

    cv2.putText(base, "DETECTIVE", (240, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)

    img1 = base.copy()
    img2 = base.copy()

    # Add 4 intentional differences to img2
    cv2.circle(img2, (150, 120), 30, (0, 0, 255), -1)
    cv2.rectangle(img2, (600, 100), (680, 160), (0, 255, 0), -1)
    cv2.circle(img2, (400, 480), 25, (255, 0, 0), -1)
    cv2.rectangle(img2, (100, 450), (160, 520), (0, 255, 255), -1)

    # Apply geometric distortion: 3-degree rotation, 1.02x scale, and (+15, -10) shift
    rot_matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 3.0, 1.02)
    rot_matrix[:, 2] += (15.0, -10.0)
    img2 = cv2.warpAffine(img2, rot_matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Apply brightness reduction and additive Gaussian noise
    img2 = np.clip(img2.astype(np.float32) * 0.75 + 20.0, 0, 255).astype(np.uint8)
    noise = rng.normal(0.0, 8.0, img2.shape)
    img2 = np.clip(img2.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img1, img2


def add_label(image: np.ndarray, text: str) -> np.ndarray:
    """
    Draw a red label in the top-left corner of a grayscale or BGR image.
    """
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    cv2.putText(canvas, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
    return canvas

def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    # Select input mode
    if len(sys.argv) == 3 and Path(sys.argv[1]).is_file() and Path(sys.argv[2]).is_file():
        img1, img2 = load_images(sys.argv[1], sys.argv[2])

    elif len(sys.argv) == 3:
        catalog = load_categories_and_levels("game_images")
        category_key = sys.argv[1].lower()
        level_key = sys.argv[2].lower()

        if category_key not in catalog:
            raise KeyError(f"Category '{category_key}' not found.")

        matched_level = next(
            (item for item in catalog[category_key]
             if str(item["level_id"]).lower() == level_key),
            None
        )

        if matched_level is None:
            raise KeyError(f"Level '{level_key}' not found.")

        img1, img2 = load_images(
            str(matched_level["image1"]),
            str(matched_level["image2"])
        )

    else:
        img1, img2 = generate_synthetic_pair()

    # Run preprocessing
    result = preprocess_images(
        img1, img2,
        filter_method="gaussian",
        use_clahe=False
    )

    # Calculate differences
    raw_diff = cv2.absdiff(
        to_grayscale(img1),
        to_grayscale(img2)
    )

    processed_diff = cv2.absdiff(
        result["ref_filtered"],
        result["aligned_filtered"]
    )

    # Print results
    print("Alignment method:", result["alignment_method"])
    print("Inlier ratio:", result["inlier_ratio"])
    print("Mean diff (raw):", round(float(raw_diff.mean()), 2))
    print("Mean diff (preprocessed):", round(float(processed_diff.mean()), 2))
   

    changed_pixels = np.count_nonzero(
        result["aligned_color"] != result["ref_color"])
    total_pixels = result["ref_color"].size
    print("Brightness correction changed values:", 
          round((changed_pixels / total_pixels) * 100, 2), "%")

    # Prepare colorful images
    original1 = add_label(img1, "Original Image 1")
    original2 = add_label(img2, "Original Image 2")

    aligned = add_label(
        result["aligned_color"],
        "Aligned Color Image"
    )

    raw_result = add_label(raw_diff, "Preprocessing OFF")
    processed_result = add_label(processed_diff, "Preprocessing ON")

    # Save images
    cv2.imwrite("outputs/original_image_1.png", original1)
    cv2.imwrite("outputs/original_image_2.png", original2)
    cv2.imwrite("outputs/aligned_color.png", aligned)
    cv2.imwrite("outputs/raw_difference.png", raw_result)
    cv2.imwrite("outputs/processed_difference.png", processed_result)

    # Create comparison
    top_row = np.hstack([original1, original2])
    bottom_row = np.hstack([raw_result, processed_result])

    comparison = np.vstack([top_row, bottom_row])

    cv2.imwrite("outputs/comparison.png", comparison)

    print("All comparison images saved successfully!")


if __name__ == "__main__":
    main()
