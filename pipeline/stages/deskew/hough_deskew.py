"""Deskew using the Probabilistic Hough Line Transform."""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "max_angle",
        "type": "slider",
        "label": "Max skew angle (°)",
        "min": 1, "max": 20, "step": 1, "default": 10,
    },
    {
        "name": "min_line_length_ratio",
        "type": "slider",
        "label": "Min line length (% of image width)",
        "min": 5, "max": 50, "step": 5, "default": 20,
    },
]

# Computed transform values the user can inspect/override in the UI
RESULT_SCHEMA: list[dict] = [
    {
        "name": "skew_angle_degrees",
        "type": "slider",
        "label": "Skew correction (°)",
        "min": -20, "max": 20, "step": 0.1, "default": 0.0,
        "marks": {-20: "-20°", -10: "-10°", 0: "0°", 10: "10°", 20: "20°"},
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    max_angle = float(params.get("max_angle", 10))
    min_ll_ratio = float(params.get("min_line_length_ratio", 20)) / 100.0

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
    min_line_length = int(w * min_ll_ratio)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=max(30, int(w * 0.02)),
        minLineLength=min_line_length,
        maxLineGap=int(w * 0.02),
    )

    if lines is None:
        return ToolResult(
            stage="deskew", tool_name="hough_deskew",
            params={"skew_angle_degrees": 0.0},
            confidence=0.0, warnings=["No lines detected; assuming 0° skew."],
        )

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        # Normalise to -45..45
        if angle > 45:
            angle -= 90
        elif angle < -45:
            angle += 90
        if abs(angle) <= max_angle:
            angles.append(angle)

    if not angles:
        return ToolResult(
            stage="deskew", tool_name="hough_deskew",
            params={"skew_angle_degrees": 0.0},
            confidence=0.3, warnings=["All detected lines exceeded max_angle; skipping deskew."],
        )

    median_angle = float(np.median(angles))
    confidence = min(1.0, len(angles) / 20.0)

    return ToolResult(
        stage="deskew", tool_name="hough_deskew",
        params={"skew_angle_degrees": round(median_angle, 3)},
        confidence=round(confidence, 3), warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    angle = float(result["params"].get("skew_angle_degrees", 0.0))
    if abs(angle) < 0.05:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Expand output canvas so corners are not clipped
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(image, M, (new_w, new_h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


TOOL: ToolSpec = {
    "stage": "deskew",
    "name": "hough_deskew",
    "display_name": "Hough Transform Deskew",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
