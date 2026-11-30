# -*- coding: utf-8 -*-
from typing import Dict, Tuple
import cv2
import numpy as np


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
    ref: np.ndarray,
    moving: np.ndarray,
    max_features: int = 5000,
    keep_ratio: float = 0.25,
) -> Tuple[np.ndarray, bool, float]:
    g1 = to_grayscale(ref)
    g2 = to_grayscale(moving)

    orb = cv2.ORB_create(nfeatures=max_features)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return moving.copy(), False, 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des2, des1)
    matches = sorted(matches, key=lambda m: m.distance)

    keep_count = max(int(len(matches) * keep_ratio), 10)
    matches = matches[:keep_count]
    if len(matches) < 10:
        return moving.copy(), False, 0.0

    pts_moving = np.float32([kp2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_ref = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(pts_moving, pts_ref, cv2.RANSAC, 5.0)
    if homography is None or mask is None:
        return moving.copy(), False, 0.0

    inlier_ratio = float(mask.sum()) / float(len(mask))
    if inlier_ratio < 0.30:
        return moving.copy(), False, inlier_ratio

    h, w = ref.shape[:2]
    aligned = cv2.warpPerspective(
        moving,
        homography,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, True, inlier_ratio


def align_ecc(
    ref: np.ndarray,
    moving: np.ndarray,
    iterations: int = 100,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, bool]:
    g1 = to_grayscale(ref).astype(np.float32)
    g2 = to_grayscale(moving).astype(np.float32)

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)

    try:
        _, warp_matrix = cv2.findTransformECC(
            g1, g2, warp_matrix, cv2.MOTION_AFFINE, criteria, None, 5
        )
    except cv2.error:
        return moving.copy(), False

    h, w = ref.shape[:2]
    aligned = cv2.warpAffine(
        moving,
        warp_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, True


def equalize_brightness(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    # Convert images to LAB color space
    lab_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB)
    lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    # Extract brightness channels
    l_ref = lab_ref[:, :, 0].astype(np.float32)
    l_img = lab_img[:, :, 0].astype(np.float32)

    # Calculate brightness statistics
    mean_ref = float(l_ref.mean())
    std_ref = float(l_ref.std())

    mean_img = float(l_img.mean())
    std_img = float(l_img.std()) + 1e-6

    # Adjust brightness
    l_new = ((l_img - mean_img) / std_img) * std_ref + mean_ref

    # Replace only the brightness channel
    lab_img[:, :, 0] = np.clip(l_new, 0, 255).astype(np.uint8)

    # Convert back to color image
    return cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR)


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
    filter_method: str = "gaussian",
    use_clahe: bool = False,
) -> Dict[str, object]:
    aligned, ok, inlier_ratio = align_images(img1, img2)
    alignment_method = "ORB+RANSAC"

    if not ok:
        aligned, ok = align_ecc(img1, img2)
        alignment_method = "ECC" if ok else "none"
        inlier_ratio = 0.0

    brightness_corrected = equalize_brightness(img1, aligned)

    g1 = to_grayscale(img1)
    g2 = to_grayscale(brightness_corrected)

    if use_clahe:
        g1 = apply_clahe(g1)
        g2 = apply_clahe(g2)

    f1 = filter_image(g1, method=filter_method)
    f2 = filter_image(g2, method=filter_method)

    return {
        "ref_color": img1,
        "aligned_color": brightness_corrected,
        "ref_filtered": f1,
        "aligned_filtered": f2,
        "alignment_method": alignment_method,
        "inlier_ratio": inlier_ratio,
    }