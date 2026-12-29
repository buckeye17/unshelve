"""Crop scanner-bed borders via row/column intensity profiles.

Estimates page brightness from the image centre and background brightness
from the outer frame, then walks inward from each edge until enough of the
row/column is page-bright. Suited to flatbed scans where the page is
surrounded by a dark lid, bed, or shadow border.
"""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "padding_px",
        "type": "slider",
        "label": "Padding (px)",
        "min": 0, "max": 60, "step": 2, "default": 10,
        "about": "Pixels to leave around the edges found.",
    },
    {
        "name": "min_fill",
        "type": "slider",
        "label": "Min page fill per row/col (%)",
        "min": 10, "max": 90, "step": 5, "default": 40,
        "about": "How much of a row or column must be paper to count as "
                 "the page.",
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


def _first_run_start(ok: np.ndarray, run: int) -> int | None:
    """Index of the first position where *ok* holds for *run* consecutive
    entries, or None if no such run exists."""
    if ok.size < run:
        return None
    conv = np.convolve(ok.astype(np.int32), np.ones(run, dtype=np.int32), mode="valid")
    idx = np.flatnonzero(conv == run)
    return int(idx[0]) if idx.size else None


def compute(image: np.ndarray, params: dict) -> ToolResult:
    pad = int(params.get("padding_px", 10))
    min_fill = float(params.get("min_fill", 40)) / 100.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape

    warnings: list[str] = []
    full_box = [0, 0, w, h]

    # Background level from the outer frame; page level from the centre region
    t = max(2, int(0.02 * min(h, w)))
    frame = np.concatenate([
        gray[:t].ravel(), gray[-t:].ravel(),
        gray[:, :t].ravel(), gray[:, -t:].ravel(),
    ])
    bg = float(np.median(frame))
    centre = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    page = float(np.median(centre)) if centre.size else float(np.median(gray))
    contrast = abs(page - bg)

    if contrast < 10:
        return ToolResult(
            stage="crop", tool_name="edge_profile_crop",
            params={"crop_box": full_box},
            confidence=0.1,
            warnings=["Page and border have similar brightness; no border detected."],
        )

    thresh_val = (page + bg) / 2.0
    page_mask = gray > thresh_val if page > bg else gray < thresh_val

    row_frac = page_mask.mean(axis=1)
    col_frac = page_mask.mean(axis=0)
    run_rows = max(3, int(0.01 * h))
    run_cols = max(3, int(0.01 * w))

    top = _first_run_start(row_frac >= min_fill, run_rows)
    bottom_rev = _first_run_start(row_frac[::-1] >= min_fill, run_rows)
    left = _first_run_start(col_frac >= min_fill, run_cols)
    right_rev = _first_run_start(col_frac[::-1] >= min_fill, run_cols)

    if top is None or bottom_rev is None or left is None or right_rev is None:
        return ToolResult(
            stage="crop", tool_name="edge_profile_crop",
            params={"crop_box": full_box},
            confidence=0.1,
            warnings=["No page-bright band found on one or more axes; using full image."],
        )

    bottom = h - bottom_rev
    right = w - right_rev
    if right - left < 0.05 * w or bottom - top < 0.05 * h:
        return ToolResult(
            stage="crop", tool_name="edge_profile_crop",
            params={"crop_box": full_box},
            confidence=0.1,
            warnings=["Detected page region is implausibly small; using full image."],
        )

    box = [
        max(0, left - pad),
        max(0, top - pad),
        min(w, right + pad),
        min(h, bottom + pad),
    ]
    area_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / float(h * w)
    confidence = min(1.0, contrast / 80.0)
    if area_ratio < 0.2:
        confidence *= 0.5
        warnings.append("Detected page covers under 20% of the scan; verify the crop.")

    return ToolResult(
        stage="crop", tool_name="edge_profile_crop",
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
    "name": "edge_profile_crop",
    "display_name": "Edge Profile Crop",
    "about": "Cuts along the edges of the paper and keeps the page as it "
             "is, with its own margins. For picture books, whose pages "
             "have no block of text, lying straight on a dark "
             "background. Turn the step margin off with it.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
