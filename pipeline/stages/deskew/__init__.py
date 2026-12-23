"""Shared pixel operation for the deskew tools."""
from __future__ import annotations

import cv2
import numpy as np

# Many scans end in one or two rows or columns of pure white. Repeated into
# the corners that rotating opens up, they would put a white strip around the
# scanner bed, which the crop then no longer finds at the scan's edge.
_RIM_PX = 4


def rotate_expanded(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate counter-clockwise by a small angle on a canvas large enough to
    keep the corners, repeating the scan's edge into what opens up."""
    if abs(angle_degrees) < 0.05:
        return image
    h, w = image.shape[:2]
    if min(h, w) > 4 * _RIM_PX:
        r = _RIM_PX
        image = cv2.copyMakeBorder(image[r:-r, r:-r], r, r, r, r,
                                   cv2.BORDER_REPLICATE)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_degrees, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
