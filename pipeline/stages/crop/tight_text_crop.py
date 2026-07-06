"""Crop pixel-tight to the printed text/content.

Groups ink into text lines, filters out scanner artefacts (border shadows,
thin edge lines, isolated stray marks), then measures the crop box on the
actual ink pixels of what remains — no dilation slop. Designed for the
margin-normalisation workflow: crop dead tight here, re-introduce uniform
margins at export.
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
        "min": 0, "max": 60, "step": 2, "default": 0,
    },
    {
        "name": "min_blob_area_px",
        "type": "slider",
        "label": "Ignore blobs smaller than (px²)",
        "min": 10, "max": 500, "step": 10, "default": 80,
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

# A component may be dropped as a stray mark if it holds under 1% of the ink,
# sits more than 3% of the image dimension away from the rest, AND lies
# outside the rest's span on the perpendicular axis. The last condition keeps
# page furniture: a page number below the body text is centred within the
# text column and must survive, while a pen slash in the corner must not.
_STRAY_INK_SHARE = 0.01
_STRAY_GAP_RATIO = 0.03
_STRAY_SPAN_SLACK = 0.02


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    bs = min(31, min(h, w) - (1 - min(h, w) % 2))
    bs = max(3, bs if bs % 2 == 1 else bs - 1)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bs, 15,
    )
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _trim_stray_marks(comps: list[dict], w: int, h: int,
                      warnings: list[str]) -> list[dict]:
    """Iteratively drop small components that alone push out a box edge and
    sit clearly apart from the remaining content."""
    kept = list(comps)
    total_ink = sum(c["area"] for c in kept) or 1
    for _ in range(8):
        if len(kept) <= 1:
            break
        dropped = None
        for axis, dim in ((0, w), (1, h)):
            other, odim = 1 - axis, h if axis == 0 else w
            lo = min(c["box"][axis] for c in kept)
            hi = max(c["box"][axis + 2] for c in kept)
            for c in kept:
                if c["area"] / total_ink >= _STRAY_INK_SHARE:
                    continue
                rest = [o for o in kept if o is not c]
                if c["box"][axis] == lo and all(o["box"][axis] > lo for o in rest):
                    gap = min(o["box"][axis] for o in rest) - c["box"][axis + 2]
                elif c["box"][axis + 2] == hi and all(o["box"][axis + 2] < hi for o in rest):
                    gap = c["box"][axis] - max(o["box"][axis + 2] for o in rest)
                else:
                    continue
                if gap <= _STRAY_GAP_RATIO * dim:
                    continue
                # Aligned with the rest on the perpendicular axis → page
                # furniture (page number, header), not a stray mark
                slack = _STRAY_SPAN_SLACK * odim
                span_lo = min(o["box"][other] for o in rest) - slack
                span_hi = max(o["box"][other + 2] for o in rest) + slack
                centre = (c["box"][other] + c["box"][other + 2]) / 2.0
                if span_lo <= centre <= span_hi:
                    continue
                dropped = c
                break
            if dropped:
                break
        if not dropped:
            break
        kept.remove(dropped)
        warnings.append("Ignored an isolated stray mark outside the text region.")
    return kept


def compute(image: np.ndarray, params: dict) -> ToolResult:
    margin = int(params.get("margin_px", 0))
    min_blob = int(params.get("min_blob_area_px", 80))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
    full_box = [0, 0, w, h]
    warnings: list[str] = []

    ink = _ink_mask(gray)

    # Merge characters/words into line blobs (horizontal close only — it
    # does not extend the ink's true extents)
    wk = max(15, int(round(0.015 * w)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, j]) for j in range(5))
        if area >= min_blob:
            comps.append({"id": i, "box": (x, y, x + bw, y + bh), "area": area})

    if not comps:
        return ToolResult(
            stage="crop", tool_name="tight_text_crop",
            params={"crop_box": full_box},
            confidence=0.0,
            warnings=["No content detected; using full image."],
        )
    total_ink_all = sum(c["area"] for c in comps)

    # Border-touching blobs are usually scanner shadow, not content
    interior = [c for c in comps
                if c["box"][0] > 0 and c["box"][1] > 0
                and c["box"][2] < w and c["box"][3] < h]
    if interior:
        if len(interior) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(interior)} blob(s) touching the image border."
            )
        comps = interior
    else:
        warnings.append("All content blobs touch the image border; kept them anyway.")

    # Long hairline blobs are page-edge shadows or fold lines, not text
    def _is_hairline(c: dict) -> bool:
        bw = c["box"][2] - c["box"][0]
        bh = c["box"][3] - c["box"][1]
        return (bh <= 3 and bw >= 20 * bh) or (bw <= 3 and bh >= 20 * bw)

    solid = [c for c in comps if not _is_hairline(c)]
    if solid:
        if len(solid) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(solid)} hairline blob(s) (page edges/folds)."
            )
        comps = solid

    comps = _trim_stray_marks(comps, w, h, warnings)

    # Tight box: measured on the raw ink pixels of the kept components,
    # not on their (closed) blob outlines
    keep_mask = np.isin(labels, [c["id"] for c in comps])
    ys, xs = np.nonzero((ink > 0) & keep_mask)
    if xs.size == 0:
        return ToolResult(
            stage="crop", tool_name="tight_text_crop",
            params={"crop_box": full_box},
            confidence=0.0,
            warnings=warnings + ["Kept components contained no ink; using full image."],
        )

    box = [
        max(0, int(xs.min()) - margin),
        max(0, int(ys.min()) - margin),
        min(w, int(xs.max()) + 1 + margin),
        min(h, int(ys.max()) + 1 + margin),
    ]

    kept_share = sum(c["area"] for c in comps) / float(total_ink_all)
    confidence = round(min(1.0, kept_share), 3)
    area_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / float(h * w)
    if area_ratio < 0.05:
        confidence = round(confidence * 0.5, 3)
        warnings.append("Content box covers under 5% of the scan; verify the crop.")

    return ToolResult(
        stage="crop", tool_name="tight_text_crop",
        params={"crop_box": box},
        confidence=confidence, warnings=warnings,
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
    "name": "tight_text_crop",
    "display_name": "Tight Text Crop",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
