# -*- coding: utf-8 -*-
from typing import Dict, Tuple
import cv2
import numpy as np

if __package__:
    from .alignment import AlignmentError, ecc_transform, orb_transform, register, warp_with_overlap
else:
    from alignment import AlignmentError, ecc_transform, orb_transform, register, warp_with_overlap


def load_images(path1: str, path2: str, max_size: int = 900) -> Tuple[np.ndarray, np.ndarray]:
    img1 = cv2.imread(str(path1), cv2.IMREAD_COLOR)
    img2 = cv2.imread(str(path2), cv2.IMREAD_COLOR)

    if img1 is None or img2 is None:
        raise FileNotFoundError(f"Could not read one or both images: '{path1}' or '{path2}'")

    h, w = img1.shape[:2]
    scale = max_size / float(max(h, w))
    if scale < 1.0:
        img1 = cv2.resize(img1, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    h, w = img1.shape[:2]
    img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_AREA)
    return img1, img2


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def align_images(
    ref: np.ndarray, moving: np.ndarray, max_features: int = 5000, keep_ratio: float = 0.25,
) -> Tuple[np.ndarray, bool, float]:
    matrix, score, _ = orb_transform(to_grayscale(ref), to_grayscale(moving), max_features, keep_ratio)
    if matrix is None:
        return moving.copy(), False, score
    image, _ = warp_with_overlap(moving, matrix, ref.shape[:2])
    return image, True, score


def align_ecc(
    ref: np.ndarray, moving: np.ndarray, iterations: int = 100, eps: float = 1e-6,
) -> Tuple[np.ndarray, bool]:
    matrix, _, _ = ecc_transform(to_grayscale(ref), to_grayscale(moving), iterations, eps)
    if matrix is None:
        return moving.copy(), False
    image, _ = warp_with_overlap(moving, matrix, ref.shape[:2])
    return image, True


def equalize_brightness(ref: np.ndarray, img: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    # Naz's global LAB lightness mean/std correction, restricted to real overlap.
    lab_ref, lab_img = (cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
                        for image in (ref, img))
    if valid is None:
        valid = np.ones(ref.shape[:2], dtype=bool)
    target, source = lab_ref[:, :, 0][valid], lab_img[:, :, 0][valid]
    mean_ref, mean_img = float(target.mean()), float(source.mean())
    std_ref, std_img = float(target.std()), float(source.std())
    if min(std_ref, std_img) < 1e-6 or (mean_ref == mean_img and std_ref == std_img):
        return img.copy()
    l = lab_img[:, :, 0]
    l[valid] = np.clip((source - mean_img) * (std_ref / std_img) + mean_ref, 0., 100.)
    adjusted = np.rint(cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR) * 255).astype(np.uint8)
    adjusted[~valid] = img[~valid]
    return adjusted


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    return clahe.apply(gray)


def filter_image(gray: np.ndarray, method: str = "gaussian") -> np.ndarray:
    mode = method.lower().strip()
    if mode == "gaussian":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if mode == "median":
        return cv2.medianBlur(gray, 5)
    if mode == "bilateral":
        return cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    raise ValueError(f"Unsupported filter method: '{method}'")


def preprocess_images(
    img1: np.ndarray,
    img2: np.ndarray,
    filter_method: str | None = "gaussian",
    use_clahe: bool = False,
    *,
    strict_alignment: bool = False,
) -> Dict[str, object]:
    """Return BGR color stages and preserve filtered grayscale for legacy callers."""
    try:
        registration = register(img1, img2)
    except AlignmentError as error:
        if strict_alignment or img1.shape != img2.shape:
            raise
        aligned = img2.copy()
        valid = np.ones(img1.shape[:2], bool)
        matrix = None
        method, ratio, attempts = "none", 0., error.attempts
    else:
        aligned, valid = registration.image, registration.valid_overlap
        matrix = registration.moving_to_reference
        method, ratio, attempts = registration.method, registration.inlier_ratio, registration.attempts
    corrected = aligned if method == "identical" else equalize_brightness(img1, aligned, valid)
    result = {
        "ref_color": img1,
        "aligned_color": corrected,
        "valid_overlap": valid,
        "transform": matrix,
        "reference_to_moving": None if matrix is None else np.linalg.inv(matrix),
        "coordinate_reference": "image_a",
        "alignment_success": matrix is not None,
        "alignment_method": method,
        "inlier_ratio": ratio,
        "alignment_attempts": attempts,
    }
    if filter_method is not None:
        g1, g2 = to_grayscale(img1), to_grayscale(corrected)
        if use_clahe:
            g1, g2 = apply_clahe(g1), apply_clahe(g2)
        result["ref_filtered"] = filter_image(g1, method=filter_method)
        result["aligned_filtered"] = filter_image(g2, method=filter_method)
    return result
