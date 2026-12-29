"""Enhancement via CLAHE (Contrast Limited Adaptive Histogram Equalisation)."""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "clip_limit",
        "type": "slider",
        "label": "Clip limit",
        "min": 1, "max": 10, "step": 1, "default": 2,
        "about": "How much contrast may be added. Raise it for pale "
                 "print; above 4 the other side of the paper starts to "
                 "show.",
    },
    {
        "name": "tile_grid_size",
        "type": "slider",
        "label": "Tile grid size",
        "min": 4, "max": 32, "step": 4, "default": 8,
    },
]

# Computed transform values the user can inspect/override in the UI
RESULT_SCHEMA: list[dict] = [
    {
        "name": "clip_limit",
        "type": "slider",
        "label": "Clip limit",
        "min": 1, "max": 10, "step": 0.5, "default": 2,
    },
    {
        "name": "tile_grid_size",
        "type": "slider",
        "label": "Tile grid size",
        "min": 4, "max": 32, "step": 4, "default": 8,
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    clip_limit = float(params.get("clip_limit", 2))
    tile_grid_size = int(params.get("tile_grid_size", 8))
    return ToolResult(
        stage="enhance", tool_name="clahe_enhance",
        params={"clip_limit": clip_limit, "tile_grid_size": tile_grid_size},
        confidence=None, warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    clip_limit = float(result["params"].get("clip_limit", 2.0))
    tile_grid_size = int(result["params"].get("tile_grid_size", 8))
    tgs = (tile_grid_size, tile_grid_size)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tgs)

    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = clahe.apply(l_ch)
        enhanced_lab = cv2.merge([l_ch, a_ch, b_ch])
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    else:
        return clahe.apply(image)


TOOL: ToolSpec = {
    "stage": "enhance",
    "name": "clahe_enhance",
    "display_name": "CLAHE Enhancement",
    "about": "Evens out light and contrast. The standard.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
