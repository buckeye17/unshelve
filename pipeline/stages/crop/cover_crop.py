"""Keep a page whole, for covers.

The scanner already trims a cover to its edges, and no crop can tell a
cover's design from a hand or the scanner bed, so nothing is cut away or
painted over; the box can be adjusted by hand. The later clean-up stages
leave a page alone when this tool has marked it as a cover (see
pipeline.runner.run_stage).

Chosen automatically for the first and last scan when they look like covers
(pipeline.book.covers), and by hand for any other page.
"""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult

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
    return ToolResult(
        stage="crop", tool_name="cover_crop",
        params={"crop_box": [0, 0, w, h], "page_box": [0, 0, w, h],
                "image_size": [w, h], "cover": True},
        confidence=None,
        warnings=["Treated as a cover: only straightened and scaled."],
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
    "name": "cover_crop",
    "display_name": "Cover (keep whole, in colour)",
    "parameter_schema": [],
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
