"""Sobel magnitude and directional evidence with optional local tolerance."""
import cv2
import numpy as np


def sobel(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale derivatives so a unit axis-aligned step has magnitude one."""
    return tuple(cv2.Sobel(image, cv2.CV_32F, dx, dy, ksize=3, scale=0.25,
                           borderType=cv2.BORDER_REFLECT) for dx, dy in ((1, 0), (0, 1)))


def gradient_difference(a: np.ndarray, b: np.ndarray, radius: int, discount: float) -> np.ndarray:
    """Compare vectors, optionally discounting responses with nearby matches both ways."""
    ax, ay = sobel(a)
    bx, by = sobel(b)
    exact = np.hypot(ax - bx, ay - by)
    if radius == 0 or discount == 0:
        return exact
    padding = ((radius, radius), (radius, radius))
    pa = [np.pad(channel, padding, mode="edge") for channel in (ax, ay)]
    pb = [np.pad(channel, padding, mode="edge") for channel in (bx, by)]
    forward, reverse = exact.copy(), exact.copy()
    height, width = a.shape
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            patch = np.s_[y:y + height, x:x + width]
            np.minimum(forward, np.hypot(ax - pb[0][patch], ay - pb[1][patch]), out=forward)
            np.minimum(reverse, np.hypot(bx - pa[0][patch], by - pa[1][patch]), out=reverse)
    return (1 - discount) * exact + discount * np.maximum(forward, reverse)

