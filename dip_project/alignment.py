"""Naz's ORB and ECC registration with explicit geometry and overlap."""
from dataclasses import dataclass

import cv2
import numpy as np


class AlignmentError(ValueError):
    """Neither estimator supplied a reliable map into the reference frame."""

    def __init__(self, attempts):
        self.attempts = attempts
        super().__init__("Alignment failed: " + "; ".join(
            f"{item['method']}: {item['status']}" for item in attempts))


@dataclass(frozen=True)
class Registration:
    image: np.ndarray
    valid_overlap: np.ndarray
    moving_to_reference: np.ndarray
    method: str
    inlier_ratio: float
    attempts: list[dict]


def orb_transform(ref, moving, max_features=5000, keep_ratio=.25):
    orb = cv2.ORB_create(nfeatures=max_features)
    kp_a, desc_a = orb.detectAndCompute(ref, None)
    kp_b, desc_b = orb.detectAndCompute(moving, None)
    if desc_a is None or desc_b is None or min(len(kp_a), len(kp_b)) < 10:
        return None, 0., "insufficient ORB keypoints"
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(desc_b, desc_a), key=lambda item: item.distance)
    matches = matches[:max(int(len(matches) * keep_ratio), 10)]
    if len(matches) < 10:
        return None, 0., "insufficient ORB matches"
    points_b = np.float32([kp_b[m.queryIdx].pt for m in matches])
    points_a = np.float32([kp_a[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.findHomography(points_b, points_a, cv2.RANSAC, 5.)
    if matrix is None or inliers is None:
        return None, 0., "RANSAC returned no homography"
    ratio = float(inliers.mean())
    if ratio < .30:
        return None, ratio, "RANSAC inlier ratio below 0.30"
    return matrix, ratio, "estimated"


def ecc_transform(ref, moving, iterations=100, eps=1e-6):
    # ECC's estimation inputs share the top-left pixel origin. The output
    # transform is still applied to the original, full-size moving image.
    h, w = (min(a, b) for a, b in zip(ref.shape, moving.shape))
    ref, moving = ref[:h, :w], moving[:h, :w]
    criteria = cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps
    try:
        score, inverse = cv2.findTransformECC(
            ref.astype(np.float32), moving.astype(np.float32),
            np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, criteria, None, 5,
        )
    except cv2.error as error:
        return None, None, f"ECC did not converge (OpenCV code {error.code})"
    if not np.isfinite(score):
        return None, None, "ECC returned a non-finite score"
    # OpenCV ECC returns reference -> moving. Store the forward mapping.
    return np.vstack((cv2.invertAffineTransform(inverse), (0., 0., 1.))), float(score), "estimated"


def warp_with_overlap(moving, matrix, shape):
    """Apply one actual forward warp and keep only fully supported linear samples."""
    height, width = shape
    size = width, height
    warped = cv2.warpPerspective(moving, matrix, size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    support = cv2.warpPerspective(np.ones(moving.shape[:2], np.float32), matrix, size,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, support >= 1.0 - 1e-6


def _correlation(a, b, valid):
    x, y = a[valid].astype(np.float64), b[valid].astype(np.float64)
    if x.size < 4:
        return None
    x -= x.mean()
    y -= y.mean()
    norm = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / norm) if norm else None


def _plausibility(matrix, shape):
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-9:
        return None, "singular or non-finite matrix"
    h, w = shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    homogeneous = np.c_[corners, np.ones(4)] @ matrix.T
    z = homogeneous[:, 2]
    if not (np.all(z > 1e-9) or np.all(z < -1e-9)):
        return None, "projective horizon crosses the image"
    mapped = (homogeneous[:, :2] / z[:, None]).astype(np.float32)
    relative_area = cv2.contourArea(mapped, oriented=True) / (w * h)
    displacement = float(np.linalg.norm(mapped - corners, axis=1).max())
    if not .70 <= relative_area <= 1.40 or displacement > .25 * np.hypot(w, h):
        return None, "implausible scale, reflection, or corner displacement"
    return displacement, None


def register(ref, moving):
    """Prefer supported ORB geometry, then ECC. Fail explicitly when unverified."""
    shape = ref.shape[:2]
    attempts = []
    if np.array_equal(ref, moving):
        return Registration(moving.copy(), np.ones(shape, bool), np.eye(3), "identical", 0., attempts)
    gray_a, gray_b = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (ref, moving))
    identity = np.zeros(shape, np.uint8)
    common = np.zeros(shape, bool)
    h, w = (min(x, y) for x, y in zip(shape, gray_b.shape))
    identity[:h, :w] = gray_b[:h, :w]
    common[:h, :w] = True
    identity_verified = False
    for name, estimator in (("ORB+RANSAC", orb_transform), ("ECC", ecc_transform)):
        try:
            matrix, metric, status = estimator(gray_a, gray_b)
        except cv2.error as error:
            matrix, metric, status = None, None, f"estimator error (OpenCV code {error.code})"
        detail = {"method": name, "status": status,
                  "inlier_ratio" if name == "ORB+RANSAC" else "ecc_score": metric}
        attempts.append(detail)
        if matrix is None:
            continue
        detail["estimated_moving_to_reference"] = matrix.tolist() if np.isfinite(matrix).all() else None
        displacement, reason = _plausibility(matrix, moving.shape[:2])
        if reason:
            detail["status"] = reason
            continue
        warped, valid = warp_with_overlap(moving, matrix, shape)
        overlap = float(valid.mean())
        detail.update(overlap_fraction=overlap, max_corner_displacement_px=displacement)
        if overlap < .70:
            detail["status"] = "less than 70% fully supported reference coverage"
            continue
        shared = valid & common
        before = _correlation(gray_a, identity, shared)
        after = _correlation(gray_a, cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), shared)
        detail.update(correlation_before=before, correlation_after=after)
        if after is not None and before is not None and after >= .60 and after - before > .0005:
            detail["status"] = "accepted"
            return Registration(warped, valid, matrix, name, metric if name == "ORB+RANSAC" else 0., attempts)
        if ref.shape == moving.shape and before is not None and before >= .85 and displacement <= 3.0:
            identity_verified = True
        detail["status"] = "warp did not reliably improve reference agreement"
    if identity_verified:
        return Registration(moving.copy(), np.ones(shape, bool), np.eye(3),
                            "identity_verified", 0., attempts)
    raise AlignmentError(attempts)
