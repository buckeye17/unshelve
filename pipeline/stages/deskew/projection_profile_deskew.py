"""Deskew using horizontal projection profile variance maximisation."""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.deskew import rotate_expanded
from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "max_angle",
        "type": "slider",
        "label": "Max search angle (°)",
        "min": 1, "max": 20, "step": 1, "default": 10,
        "about": "A page is never taken to lean more than this.",
    },
    {
        "name": "angle_step",
        "type": "slider",
        "label": "Angle step (0.1°)",
        "min": 1, "max": 10, "step": 1, "default": 2,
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


def _profile_variance(binary: np.ndarray, angle: float) -> float:
    h, w = binary.shape
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float(np.var(rotated.sum(axis=1)))


def compute(image: np.ndarray, params: dict) -> ToolResult:
    max_angle = float(params.get("max_angle", 10))
    angle_step = float(params.get("angle_step", 2)) * 0.1

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    # Downsample for speed
    scale = min(1.0, 600 / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    angles = np.arange(-max_angle, max_angle + angle_step, angle_step)
    scores = [_profile_variance(binary, a) for a in angles]
    best_angle = float(angles[int(np.argmax(scores))])

    mx, mn = max(scores), min(scores)
    confidence = float((max(scores) - mn) / (mx - mn + 1e-9))

    return ToolResult(
        stage="deskew", tool_name="projection_profile_deskew",
        params={"skew_angle_degrees": round(best_angle, 3)},
        confidence=round(confidence, 3), warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return rotate_expanded(
        image, float(result["params"].get("skew_angle_degrees", 0.0)))


TOOL: ToolSpec = {
    "stage": "deskew",
    "name": "projection_profile_deskew",
    "display_name": "Projection Profile Deskew",
    "about": "Levels the page by how full its rows are, to a fifth of a "
             "degree. For print with hardly any straight lines, where "
             "the standard tool finds nothing to go by.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
