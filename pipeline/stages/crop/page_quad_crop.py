"""Detect the page outline as a quadrilateral and perspective-correct it.

Finds the page contour, fits a four-corner outline (approxPolyDP, falling
back to the minimum-area rectangle), and warps it to an axis-aligned
rectangle. Suited to camera captures where the page is tilted or keystoned
— cases a plain bounding-box crop handles poorly.
"""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "padding_px",
        "type": "slider",
        "label": "Padding (px)",
        "min": 0, "max": 60, "step": 2, "default": 5,
        "about": "Pixels to leave around the edges found.",
    },
    {
        "name": "min_area_ratio",
        "type": "slider",
        "label": "Min page area (% of image)",
        "min": 10, "max": 90, "step": 5, "default": 30,
        "about": "The least part of the scan that the page takes up.",
    },
]

RESULT_SCHEMA: list[dict] = [
    {
        "name": "page_quad",
        "type": "box",
        "label": "Page corners (px)",
        "components": ["TL x", "TL y", "TR x", "TR y",
                       "BR x", "BR y", "BL x", "BL y"],
    },
]


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float64)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    return np.array([
        pts[np.argmin(s)],   # TL: smallest x+y
        pts[np.argmax(d)],   # TR: largest x-y
        pts[np.argmax(s)],   # BR: largest x+y
        pts[np.argmin(d)],   # BL: smallest x-y
    ])


def _largest_contour(mask: np.ndarray, min_area: float):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    return largest if cv2.contourArea(largest) >= min_area else None


def compute(image: np.ndarray, params: dict) -> ToolResult:
    pad = int(params.get("padding_px", 5))
    min_area_ratio = float(params.get("min_area_ratio", 30)) / 100.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
    full_area = float(h * w)
    warnings: list[str] = []

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Primary: closed Canny edge map; fallback: Otsu foreground mask
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contour = _largest_contour(edges, full_area * min_area_ratio)
    if contour is None:
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(thresh) > 127:
            thresh = cv2.bitwise_not(thresh)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        contour = _largest_contour(thresh, 0)
        if contour is not None and cv2.contourArea(contour) < full_area * min_area_ratio:
            warnings.append("Page outline is below min_area_ratio; using largest region found.")

    if contour is None:
        return ToolResult(
            stage="crop", tool_name="page_quad_crop",
            params={"page_quad": [0, 0, w, 0, w, h, 0, h]},
            confidence=0.0,
            warnings=["No page outline found; using full image corners."],
        )

    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        quad = _order_corners(approx)
    else:
        quad = _order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))
        warnings.append("Outline was not a clean quadrilateral; fitted a rotated rectangle.")

    # Rectangularity: quad area vs its own min-area rect — low values mean
    # the fitted outline is probably not a page.
    quad_area = cv2.contourArea(quad.astype(np.float32))
    rect_area = float(np.prod(cv2.minAreaRect(quad.astype(np.float32))[1]))
    rectangularity = quad_area / rect_area if rect_area > 0 else 0.0
    confidence = min(1.0, (quad_area / full_area) * 1.3) * rectangularity

    # Pad: push each corner away from the centroid, clamped to the image
    if pad:
        centroid = quad.mean(axis=0)
        vecs = quad - centroid
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        quad = quad + vecs / norms * pad
    quad[:, 0] = np.clip(quad[:, 0], 0, w)
    quad[:, 1] = np.clip(quad[:, 1], 0, h)

    return ToolResult(
        stage="crop", tool_name="page_quad_crop",
        params={"page_quad": [int(round(v)) for v in quad.ravel()]},
        confidence=round(confidence, 3), warnings=warnings,
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    quad = np.array(result["params"]["page_quad"], dtype=np.float32)
    if quad.size != 8:
        return image
    src = _order_corners(quad).astype(np.float32)

    top_len = np.linalg.norm(src[1] - src[0])
    bottom_len = np.linalg.norm(src[2] - src[3])
    left_len = np.linalg.norm(src[3] - src[0])
    right_len = np.linalg.norm(src[2] - src[1])
    out_w = int(round(max(top_len, bottom_len)))
    out_h = int(round(max(left_len, right_len)))
    if out_w < 10 or out_h < 10:
        return image

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (out_w, out_h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


TOOL: ToolSpec = {
    "stage": "crop",
    "name": "page_quad_crop",
    "display_name": "Page Outline Crop (perspective)",
    "about": "Finds the four corners of the paper and pulls the page "
             "straight. For pages photographed at an angle on a dark "
             "background. Turn the step margin off with it.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
