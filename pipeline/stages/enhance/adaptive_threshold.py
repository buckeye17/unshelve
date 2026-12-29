"""Enhancement via Sauvola adaptive binarisation."""
from __future__ import annotations
import numpy as np
import cv2
from skimage.filters import threshold_sauvola

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "window_size",
        "type": "slider",
        "label": "Window size (odd px)",
        "min": 11, "max": 101, "step": 10, "default": 25,
    },
    {
        "name": "k",
        "type": "slider",
        "label": "k (sensitivity)",
        "min": 1, "max": 5, "step": 1, "default": 2,
        "scale": 0.05,
        "display_scale": True,
        "about": "How much darker than the paper print must be. Lower "
                 "keeps paler strokes, and more dirt.",
    },
]

# Computed transform values the user can inspect/override in the UI.
# Note: k here is the actual Sauvola k (the input slider value × 0.05).
RESULT_SCHEMA: list[dict] = [
    {
        "name": "window_size",
        "type": "slider",
        "label": "Window size (odd px)",
        "min": 11, "max": 101, "step": 2, "default": 25,
    },
    {
        "name": "k",
        "type": "slider",
        "label": "k (sensitivity)",
        "min": 0.05, "max": 0.25, "step": 0.01, "default": 0.1,
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    window_size = int(params.get("window_size", 25))
    if window_size % 2 == 0:
        window_size += 1
    k = float(params.get("k", 2)) * 0.05
    return ToolResult(
        stage="enhance", tool_name="adaptive_threshold",
        params={"window_size": window_size, "k": k},
        confidence=None, warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    window_size = int(result["params"].get("window_size", 25))
    k = float(result["params"].get("k", 0.1))

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    thresh = threshold_sauvola(gray, window_size=window_size, k=k)
    binary = (gray > thresh).astype(np.uint8) * 255
    # Return as 3-channel for consistency
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


TOOL: ToolSpec = {
    "stage": "enhance",
    "name": "adaptive_threshold",
    "display_name": "Adaptive Threshold (Sauvola)",
    "about": "Makes everything black and white here already, photographs "
             "too. Only for books without pictures whose pages the step "
             "binarize leaves grey.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
