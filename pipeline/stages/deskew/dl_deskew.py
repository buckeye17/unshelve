"""Deskew using a deep-learning regression model (stub).

MODEL_ID documents the intended HuggingFace model.  Until the model is
integrated this tool delegates to the Hough deskew algorithm.
"""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult
from pipeline.stages.deskew.hough_deskew import (
    compute as _hough_compute, apply as _hough_apply, RESULT_SCHEMA,
)

MODEL_ID = "mindee/doctr-db-resnet50"  # placeholder — not yet loaded
_model = None


PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "max_angle",
        "type": "slider",
        "label": "Max skew angle (°)",
        "min": 1, "max": 20, "step": 1, "default": 10,
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    # Fall back to Hough until DL model is integrated
    result = _hough_compute(image, params)
    result["tool_name"] = "dl_deskew"
    result["warnings"] = ["DL model not loaded; used Hough Transform fallback."] + result["warnings"]
    return result


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return _hough_apply(image, result)


TOOL: ToolSpec = {
    "stage": "deskew",
    "name": "dl_deskew",
    "display_name": "DL Deskew (Hough fallback)",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
