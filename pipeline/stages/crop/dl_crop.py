"""Crop via DL semantic segmentation (stub — delegates to contour_crop)."""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult
from pipeline.stages.crop.contour_crop import (
    compute as _contour_compute, apply as _contour_apply, RESULT_SCHEMA,
)

MODEL_ID = "facebook/maskformer-swin-large-coco"  # placeholder
_model = None

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "padding_px",
        "type": "slider",
        "label": "Padding (px)",
        "min": 0, "max": 60, "step": 2, "default": 10,
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    result = _contour_compute(image, params)
    result["tool_name"] = "dl_crop"
    result["warnings"] = ["DL crop model not loaded; used Contour Crop fallback."] + result["warnings"]
    return result


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return _contour_apply(image, result)


TOOL: ToolSpec = {
    "stage": "crop",
    "name": "dl_crop",
    "display_name": "DL Crop (Contour fallback)",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
