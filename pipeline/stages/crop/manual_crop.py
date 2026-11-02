"""Crop to a user-drawn bounding box.

compute() proposes no crop (the full image) — the box comes from the user:
with this tool selected, expand the Crop section and drag a rectangle on
the image in the editor. The box can then be refined by dragging any of
its sides or corners, or with the Left/Top/Right/Bottom inputs in the
pipeline panel. The page box is left at the full scan so the margin stage
measures margins from the drawn box to the scan edges.
"""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = []

RESULT_SCHEMA: list[dict] = [
    {
        "name": "crop_box",
        "type": "box",
        "label": "Crop box (px)",
        "components": ["Left", "Top", "Right", "Bottom"],
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    h, w = image.shape[:2]
    full_box = [0, 0, w, h]
    return ToolResult(
        stage="crop", tool_name="manual_crop",
        params={"crop_box": list(full_box), "page_box": list(full_box),
                "image_size": [w, h]},
        confidence=None,
        warnings=["Manual crop: expand the Crop section and drag a "
                  "rectangle on the image."],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    left, top, right, bottom = (int(v) for v in result["params"]["crop_box"])
    h, w = image.shape[:2]
    left, top = max(0, left), max(0, top)
    right, bottom = min(w, right), min(h, bottom)
    if right <= left or bottom <= top:
        return image
    return image[top:bottom, left:right]


TOOL: ToolSpec = {
    "stage": "crop",
    "name": "manual_crop",
    "display_name": "Manual Crop",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
