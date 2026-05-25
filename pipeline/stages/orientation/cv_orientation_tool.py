"""Orientation detection using projection-profile analysis.

Falls back to a classical approach (projection profile variance across candidate
rotations) rather than a CNN.  MODEL_ID is documented for future DL integration.
"""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

MODEL_ID = "microsoft/dit-base-finetuned-rvlcdip"   # future DL model placeholder
_model = None  # lazy DL cache (unused in current classical implementation)

PARAMETER_SCHEMA: list[dict] = []


def _variance_at_angle(gray: np.ndarray, angle: float) -> float:
    """Rotate *gray* by *angle* degrees and return row-sum variance."""
    h, w = gray.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    _, binary = cv2.threshold(rotated, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    row_sums = binary.sum(axis=1).astype(float)
    return float(np.var(row_sums))


def compute(image: np.ndarray, params: dict) -> ToolResult:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    # Downsample for speed
    scale = min(1.0, 400 / max(gray.shape))
    if scale < 1.0:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = gray

    candidates = [0, 90, 180, 270]
    scores = {a: _variance_at_angle(small, float(a)) for a in candidates}
    best_angle = max(scores, key=scores.__getitem__)

    # Normalise confidence: ratio of best to worst
    vals = list(scores.values())
    mx, mn = max(vals), min(vals)
    confidence = float((scores[best_angle] - mn) / (mx - mn + 1e-9))

    return ToolResult(
        stage="orientation",
        tool_name="cv_orientation_tool",
        params={"rotation_degrees": best_angle},
        confidence=round(confidence, 3),
        warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    degrees = result["params"].get("rotation_degrees", 0)
    if degrees == 0:
        return image
    k = {90: 3, 180: 2, 270: 1}.get(int(degrees) % 360, 0)
    return np.rot90(image, k=k)


TOOL: ToolSpec = {
    "stage": "orientation",
    "name": "cv_orientation_tool",
    "display_name": "CV Orientation (Projection Profile)",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
}
