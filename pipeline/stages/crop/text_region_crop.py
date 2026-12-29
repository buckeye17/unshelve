"""Crop to the union bounding box of detected text/content blobs.

Adaptive-thresholds the page, merges nearby marks into blocks, and crops to
the box enclosing every significant block plus a margin. Suited to scans
where the page fills the frame and the goal is trimming to the printed
content with uniform margins. Blobs touching the image border (scanner
shadows, lid edges) are ignored when possible.
"""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "margin_px",
        "type": "slider",
        "label": "Margin around content (px)",
        "min": 0, "max": 100, "step": 5, "default": 25,
        "about": "Paper to leave around the print, in pixels of the "
                 "scan.",
    },
    {
        "name": "min_blob_area_px",
        "type": "slider",
        "label": "Ignore blobs smaller than (px²)",
        "min": 10, "max": 500, "step": 10, "default": 80,
        "about": "Specks smaller than this are no print.",
    },
]

RESULT_SCHEMA: list[dict] = [
    {
        "name": "crop_box",
        "type": "box",
        "label": "Crop box (px)",
        "components": ["Left", "Top", "Right", "Bottom"],
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    margin = int(params.get("margin_px", 25))
    min_blob = int(params.get("min_blob_area_px", 80))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
    full_box = [0, 0, w, h]
    warnings: list[str] = []

    # Adaptive threshold: text/content → white. Block size must be odd and
    # is capped for small images.
    bs = min(31, min(h, w) - (1 - min(h, w) % 2))
    bs = max(3, bs if bs % 2 == 1 else bs - 1)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bs, 15,
    )

    # Drop isolated speckle, then merge words/lines into blocks
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = max(5, int(0.01 * min(h, w)))
    merged = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))

    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    comps = []  # (x, y, bw, bh, area)
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, j]) for j in range(5))
        if area >= min_blob:
            comps.append((x, y, bw, bh, area))

    if not comps:
        return ToolResult(
            stage="crop", tool_name="text_region_crop",
            params={"crop_box": full_box},
            confidence=0.0,
            warnings=["No content blobs detected; using full image."],
        )

    # Border-touching blobs are usually scanner shadow, not content — unless
    # dropping them leaves nothing.
    interior = [c for c in comps
                if c[0] > 0 and c[1] > 0 and c[0] + c[2] < w and c[1] + c[3] < h]
    if interior:
        if len(interior) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(interior)} blob(s) touching the image border."
            )
        kept = interior
    else:
        warnings.append("All content blobs touch the image border; kept them anyway.")
        kept = comps

    left = min(c[0] for c in kept)
    top = min(c[1] for c in kept)
    right = max(c[0] + c[2] for c in kept)
    bottom = max(c[1] + c[3] for c in kept)
    box = [
        max(0, left - margin),
        max(0, top - margin),
        min(w, right + margin),
        min(h, bottom + margin),
    ]

    coverage = sum(c[4] for c in kept) / float(sum(c[4] for c in comps))
    confidence = min(1.0, coverage)
    area_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / float(h * w)
    if area_ratio < 0.05:
        confidence *= 0.5
        warnings.append("Content box covers under 5% of the scan; verify the crop.")

    return ToolResult(
        stage="crop", tool_name="text_region_crop",
        params={"crop_box": box},
        confidence=round(confidence, 3), warnings=warnings,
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
    "name": "text_region_crop",
    "display_name": "Text Region Crop",
    "about": "Cuts around everything that is printed, without telling "
             "hands and the edges of the paper from it. For clean scans "
             "whose drawings or marks the standard tool leaves out.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
