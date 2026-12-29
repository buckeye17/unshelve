"""Scale normalisation — bring all pages to the same physical dimensions."""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "target_dpi",
        "type": "slider",
        "label": "Target DPI",
        "min": 72, "max": 600, "step": 1, "default": 300,
    },
    {
        "name": "target_width_px",
        "type": "number",
        "label": "Target width (px, 0 = auto)",
        "default": 0,
    },
    {
        "name": "target_height_px",
        "type": "number",
        "label": "Target height (px, 0 = auto)",
        "default": 0,
    },
]

# Computed transform values the user can inspect/override in the UI
# (scale_factor is derived from the target width, so it is not exposed)
RESULT_SCHEMA: list[dict] = [
    {"name": "target_width_px",  "type": "number", "label": "Width (px)",  "min": 1},
    {"name": "target_height_px", "type": "number", "label": "Height (px)", "min": 1},
]

# A4 at 300 DPI
_A4_W = 2480
_A4_H = 3508


def compute(image: np.ndarray, params: dict) -> ToolResult:
    h, w = image.shape[:2]
    target_w = int(params.get("target_width_px", 0))
    target_h = int(params.get("target_height_px", 0))

    if target_w <= 0 and target_h <= 0:
        # Default to A4 at 300 DPI, preserving aspect ratio
        scale = min(_A4_W / w, _A4_H / h)
        target_w = int(w * scale)
        target_h = int(h * scale)
    elif target_w <= 0:
        scale = target_h / h
        target_w = int(w * scale)
    elif target_h <= 0:
        scale = target_w / w
        target_h = int(h * scale)

    scale_factor = target_w / w

    return ToolResult(
        stage="scale", tool_name="uniform_scale",
        params={
            "scale_factor": round(scale_factor, 4),
            "target_width_px": target_w,
            "target_height_px": target_h,
        },
        confidence=None, warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    tw = int(result["params"]["target_width_px"])
    th = int(result["params"]["target_height_px"])
    if tw <= 0 or th <= 0:
        return image
    h, w = image.shape[:2]
    if w == tw and h == th:
        return image
    interp = cv2.INTER_AREA if tw < w else cv2.INTER_LANCZOS4
    return cv2.resize(image, (tw, th), interpolation=interp)


TOOL: ToolSpec = {
    "stage": "scale",
    "name": "uniform_scale",
    "display_name": "Uniform Scale",
    "about": "Brings all pages to the size of a sheet at 300 dpi.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
