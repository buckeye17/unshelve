"""Deskew using the Probabilistic Hough Line Transform.

The transform looks for lines in steps of a whole degree: finer steps take it
half a minute per page. The text lines then give the exact angle."""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.deskew import refine_angle, rotate_expanded
from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "max_angle",
        "type": "slider",
        "label": "Max skew angle (°)",
        "min": 1, "max": 20, "step": 1, "default": 10,
        "about": "A page is never taken to lean more than this. Raise it "
                 "when pages lie more slanted, lower it when slanted "
                 "artwork misleads the step.",
    },
    {
        "name": "min_line_length_ratio",
        "type": "slider",
        "label": "Min line length (% of image width)",
        "min": 5, "max": 50, "step": 5, "default": 20,
        "about": "How long a line must be to count. Lower it for narrow "
                 "columns and verse.",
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

    angle = refine_angle(image, float(np.median(angles)))
    confidence = min(1.0, len(angles) / 20.0)

    return ToolResult(
        stage="deskew", tool_name="hough_deskew",
        params={"skew_angle_degrees": round(angle, 3)},
        confidence=round(confidence, 3), warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return rotate_expanded(
        image, float(result["params"].get("skew_angle_degrees", 0.0)))


TOOL: ToolSpec = {
    "stage": "deskew",
    "name": "hough_deskew",
    "display_name": "Hough Transform Deskew",
    "about": "Levels the page by its lines of print. The standard.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
