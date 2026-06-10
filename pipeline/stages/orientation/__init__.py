"""Orientation stage package — shared rotation helper for its tools."""
from __future__ import annotations

import numpy as np


def rotate_image(image: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate *image* clockwise by *degrees* (the rotation_degrees convention).

    Exact quarter turns use np.rot90 (lossless); any other angle uses an
    affine warp on an expanded canvas so corners are not clipped.
    """
    degrees = float(degrees) % 360.0
    quarter = round(degrees / 90.0) * 90 % 360
    if abs(degrees - quarter) < 1e-6 or abs(degrees - quarter - 360) < 1e-6:
        k = {0: 0, 90: 3, 180: 2, 270: 1}[int(quarter)]
        return np.rot90(image, k=k) if k else image

    import cv2
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    # cv2 rotates counter-clockwise for positive angles; negate for clockwise
    M = cv2.getRotationMatrix2D(center, -degrees, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(image, M, (new_w, new_h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
