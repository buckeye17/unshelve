"""Crop via largest-contour detection on a Canny edge map."""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "padding_px",
        "type": "slider",
        "label": "Padding (px)",
        "min": 0, "max": 60, "step": 2, "default": 10,
    },
    {
        "name": "min_area_ratio",
        "type": "slider",
        "label": "Min page area (% of image)",
        "min": 10, "max": 90, "step": 5, "default": 30,
    },
]

# Computed transform values the user can inspect/override in the UI
RESULT_SCHEMA: list[dict] = [
    {
        "name": "crop_box",
        "type": "box",
        "label": "Crop box (px)",
        "components": ["Left", "Top", "Right", "Bottom"],
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    pad = int(params.get("padding_px", 10))
    min_area_ratio = float(params.get("min_area_ratio", 30)) / 100.0
    h, w = image.shape[:2]
    full_area = h * w

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu threshold — invert so page content is white
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)

    # Morphological closing to join nearby blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = [0, 0, w, h]
    confidence = 0.0
    warnings: list[str] = []

    if contours:
        # Filter by area
        valid = [c for c in contours if cv2.contourArea(c) >= full_area * min_area_ratio]
        if not valid:
            valid = contours
            warnings.append("No contour exceeded min_area_ratio; using largest available.")

        largest = max(valid, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / full_area
        x, y, bw, bh = cv2.boundingRect(largest)

        left  = max(0, x - pad)
        top   = max(0, y - pad)
        right = min(w, x + bw + pad)
        bottom = min(h, y + bh + pad)
        best_box = [left, top, right, bottom]
        confidence = min(1.0, area_ratio * 1.3)
    else:
        warnings.append("No contours found; using full image bounds.")

    return ToolResult(
        stage="crop", tool_name="contour_crop",
        params={"crop_box": best_box},
        confidence=round(confidence, 3), warnings=warnings,
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    left, top, right, bottom = result["params"]["crop_box"]
    return image[int(top):int(bottom), int(left):int(right)]


TOOL: ToolSpec = {
    "stage": "crop",
    "name": "contour_crop",
    "display_name": "Contour Crop",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
