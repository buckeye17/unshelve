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
    {
        "name": "page_box",
        "type": "box",
        "label": "Paper box (px)",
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


# Paper-edge detection: walking outward from the text box, a row/column ends
# the paper when at least this fraction of its pixels (within the text box's
# perpendicular span) is darker than the paper by the given delta, sustained
# for a couple of consecutive rows/columns. Scanner-bed background, page-edge
# shadows, and the dark rule beside a facing page all qualify; plain paper
# (including a bright facing page beyond the edge line) does not.
_PAGE_EDGE_DARK_DELTA = 50
_PAGE_EDGE_DARK_FRAC = 0.55
_PAGE_EDGE_STRONG_FRAC = 0.85
_PAGE_EDGE_RUN = 2

# A physical book page is taller than it is wide. A detected paper box wider
# than this fraction of its height means an edge was missed (e.g. the crease
# between two flush pages leaves no dark line), so the wider side falls back
# to mirroring the opposite margin.
_MAX_PAGE_ASPECT = 0.85

# Blank-page detection. Printed ink is far darker than paper (~170+ grey
# levels on the sample library), while the show-through and edge shadows
# that survive filtering on a blank page are not (~50-60). Show-through can
# occasionally beat that delta on thin paper, but it is always *blurred* by
# the paper, so a content box whose interior holds almost no sharp-gradient
# pixels is show-through, not print. A tiny box whose interior is mostly far
# darker than paper (a sliver inside the scanner-bed band) is equally
# implausible as content. Only a scan that is mostly paper-bright can be
# blank at all: covers (light text on dark art, where no dark-ink box
# exists either) must never take this path, since the paper-edge walk has
# no paper to find on them.
_MIN_INK_DELTA = 90
_MIN_BOX_SHARP = 0.01   # sharp-pixel fraction inside the content box
_BLANK_CONFIDENCE = 0.5
_BLANK_BRIGHT_LEVEL = 170
_BLANK_BRIGHT_FRAC = 0.6
# A content box confined entirely to this outer fraction of the scan on one
# side is a page-stack edge or holding finger, never a text block (real
# content starts near the margin but extends inward).
_BORDER_BAND_FRAC = 0.15

# A single component confined to the border band whose ink is clearly
# lighter than print is a holding finger's edge, a page-stack shadow, or
# gutter junk — never text. Real print measures a ≥ ~157 grey-level delta
# to paper on the sample library (a page number included); finger edges
# measure ≤ ~150. The margin keeps genuinely dark page furniture safe.
_BAND_JUNK_DELTA = 155
# A hand holding the page reaches past the border band, as blobs that sit
# entirely beside the text column. The column is anchored on the line-like
# components (at least this fraction of the widest blob — body lines, a
# figure); anything wholly outside its x-span plus the slack is junk,
# however dark (crease shadows between fingers measure like ink). Page
# furniture is safe: numbers and running heads sit within the column.
# The ink-share cap keeps the rule from ever gutting an unusual layout.
_COLUMN_MIN_WIDTH_FRAC = 0.45
_COLUMN_SLACK_FRAC = 0.02
_COLUMN_JUNK_MAX_SHARE = 0.15


def _is_paperish(gray: np.ndarray) -> bool:
    return float((gray > _BLANK_BRIGHT_LEVEL).mean()) >= _BLANK_BRIGHT_FRAC


def _in_border_band(box: list[int], w: int, h: int) -> bool:
    l, t, r, b = box
    return (r <= _BORDER_BAND_FRAC * w or l >= (1 - _BORDER_BAND_FRAC) * w
            or b <= _BORDER_BAND_FRAC * h or t >= (1 - _BORDER_BAND_FRAC) * h)


def _first_edge(frac: np.ndarray) -> int | None:
    """Index of the first paper-edge hit in *frac*: either a strongly dark
    single row/column (a crisp 1-px edge line) or _PAGE_EDGE_RUN consecutive
    moderately dark ones (a shadow band)."""
    strong = np.flatnonzero(frac >= _PAGE_EDGE_STRONG_FRAC)
    hit = frac >= _PAGE_EDGE_DARK_FRAC
    sustained = None
    if hit.size >= _PAGE_EDGE_RUN:
        conv = np.convolve(hit.astype(np.int32),
                           np.ones(_PAGE_EDGE_RUN, dtype=np.int32), mode="valid")
        idx = np.flatnonzero(conv == _PAGE_EDGE_RUN)
        sustained = int(idx[0]) if idx.size else None
    candidates = [c for c in (int(strong[0]) if strong.size else None, sustained)
                  if c is not None]
    return min(candidates) if candidates else None


def _detect_page_box(gray: np.ndarray, text_box: list[int],
                     warnings: list[str]) -> list[int]:
    """Locate the physical paper boundary around *text_box*.

    Sides where no edge is found extend to the scan border (the paper is
    clipped by, or fills, the scan there).
    """
    h, w = gray.shape
    l, t, r, b = (int(v) for v in text_box)
    # Paper brightness from the text box interior — a high percentile so a
    # dense text block (or figure) cannot drag the estimate down to ink level
    interior = gray[t:b, l:r]
    paper = float(np.percentile(interior, 85)) if interior.size \
        else float(np.median(gray))
    dark = gray < paper - _PAGE_EDGE_DARK_DELTA

    col_frac = dark[t:b, :].mean(axis=0) if b > t else np.zeros(w)
    row_frac = dark[:, l:r].mean(axis=1) if r > l else np.zeros(h)

    # Start each walk one pixel out: the box is measured on ink extents, so
    # the adjacent row/column holds at most sparse antialiasing, never a
    # mostly-dark profile.
    hit_r = _first_edge(col_frac[min(w, r + 1):])
    hit_l = _first_edge(col_frac[max(0, l - 1)::-1])
    hit_b = _first_edge(row_frac[min(h, b + 1):])
    hit_t = _first_edge(row_frac[max(0, t - 1)::-1])

    box = [
        0 if hit_l is None else max(0, l - 1 - hit_l + 1),
        0 if hit_t is None else max(0, t - 1 - hit_t + 1),
        w if hit_r is None else min(w, r + 1 + hit_r),
        h if hit_b is None else min(h, b + 1 + hit_b),
    ]

    # Implausibly wide paper: an invisible edge (flush facing page) was
    # missed. Pull the side with the larger text gap in to mirror the
    # opposite side's margin.
    for _ in range(2):
        if box[2] - box[0] <= _MAX_PAGE_ASPECT * (box[3] - box[1]):
            break
        gap_l, gap_r = l - box[0], box[2] - r
        if gap_l > gap_r:
            box[0] = l - gap_r
        else:
            box[2] = r + gap_l
        warnings.append("Paper box wider than a plausible page; "
                        "assumed symmetric side margins.")
    return box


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


def _blank_page_result(gray: np.ndarray, warnings: list[str],
                       message: str) -> ToolResult:
    """Fallback for pages with no printed content: crop to the physical
    paper (walked outward from a central seed) so the margin stage still
    emits a properly-sized blank page instead of a crop of a shadow."""
    h, w = gray.shape
    seed = [w // 4, h // 4, 3 * w // 4, 3 * h // 4]
    page_box = _detect_page_box(gray, seed, warnings)
    return ToolResult(
        stage="crop", tool_name="tight_text_crop",
        params={"crop_box": list(page_box), "page_box": list(page_box),
                "image_size": [w, h]},
        confidence=_BLANK_CONFIDENCE,
        warnings=warnings + [message],
    )


def compute(image: np.ndarray, params: dict) -> ToolResult:
    margin = int(params.get("margin_px", 0))
    min_blob = int(params.get("min_blob_area_px", 80))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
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
        if _is_paperish(gray):
            return _blank_page_result(
                gray, warnings, "No content detected; cropped to the paper.")
        return ToolResult(
            stage="crop", tool_name="tight_text_crop",
            params={"crop_box": [0, 0, w, h], "page_box": [0, 0, w, h],
                    "image_size": [w, h]},
            confidence=0.0,
            warnings=warnings + ["No content detected; using full image."],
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

    # Long hairline blobs are page-edge shadows or fold lines, not text.
    # The width allowance scales with the scan so the soft shadow band that
    # hugs a page-edge line (several px wide at 300 DPI) is caught too.
    max_hair_w = max(3, int(0.004 * w))
    max_hair_h = max(3, int(0.004 * h))

    def _is_hairline(c: dict) -> bool:
        bw = c["box"][2] - c["box"][0]
        bh = c["box"][3] - c["box"][1]
        return (bh <= max_hair_h and bw >= 15 * bh) or \
               (bw <= max_hair_w and bh >= 15 * bw)

    solid = [c for c in comps if not _is_hairline(c)]
    if solid:
        if len(solid) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(solid)} hairline blob(s) (page edges/folds)."
            )
        comps = solid

    # Faint blobs confined to the border band are holding fingers or
    # page-stack shadows, never content: real print is far darker.
    paper = float(np.percentile(gray, 75))

    def _comp_ink(c: dict, channel: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = c["box"]
        sel = (labels[y0:y1, x0:x1] == c["id"]) & (ink[y0:y1, x0:x1] > 0)
        return channel[y0:y1, x0:x1][sel]

    def _ink_delta(c: dict) -> float:
        if "ink_delta" not in c:
            vals = _comp_ink(c, gray)
            c["ink_delta"] = paper - float(np.median(vals)) \
                if vals.size else 0.0
        return c["ink_delta"]

    dark = [c for c in comps
            if not (_in_border_band(list(c["box"]), w, h)
                    and _ink_delta(c) < _BAND_JUNK_DELTA)]
    if dark:
        if len(dark) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(dark)} faint blob(s) in the "
                f"border band (finger or page-edge shadow)."
            )
        comps = dark

    # A hand holding the page reaches past the border band; its pieces all
    # sit beside the text column, so anchor the column on the line-like
    # blobs and drop whatever lies wholly outside its horizontal span.
    max_width = max(c["box"][2] - c["box"][0] for c in comps)
    core = [c for c in comps
            if c["box"][2] - c["box"][0] >= _COLUMN_MIN_WIDTH_FRAC * max_width]
    if core:
        slack = _COLUMN_SLACK_FRAC * w
        span_l = min(c["box"][0] for c in core) - slack
        span_r = max(c["box"][2] for c in core) + slack
        beside = [c for c in comps
                  if c["box"][2] <= span_l or c["box"][0] >= span_r]
        total_ink = sum(c["area"] for c in comps) or 1
        if beside and len(beside) < len(comps) and \
                sum(c["area"] for c in beside) / total_ink \
                < _COLUMN_JUNK_MAX_SHARE:
            warnings.append(
                f"Ignored {len(beside)} blob(s) beside the text column "
                f"(hand in frame or gutter junk)."
            )
            comps = [c for c in comps if c not in beside]

    comps = _trim_stray_marks(comps, w, h, warnings)

    # Tight box: measured on the raw ink pixels of the kept components,
    # not on their (closed) blob outlines
    keep_mask = np.isin(labels, [c["id"] for c in comps])
    ys, xs = np.nonzero((ink > 0) & keep_mask)
    if xs.size == 0:
        if _is_paperish(gray):
            return _blank_page_result(
                gray, warnings,
                "Kept components contained no ink; cropped to the paper.")
        return ToolResult(
            stage="crop", tool_name="tight_text_crop",
            params={"crop_box": [0, 0, w, h], "page_box": [0, 0, w, h],
                    "image_size": [w, h]},
            confidence=0.0,
            warnings=warnings + ["Kept components contained no ink; using full image."],
        )

    box = [
        max(0, int(xs.min()) - margin),
        max(0, int(ys.min()) - margin),
        min(w, int(xs.max()) + 1 + margin),
        min(h, int(ys.max()) + 1 + margin),
    ]

    area_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / float(h * w)

    # Blank-page guard: when the surviving "ink" is barely darker than paper
    # or carries no sharp edges, it is show-through or shadow, not print
    # (dark slivers inside the scanner-bed band or gutter are blurry too,
    # so the sharpness test covers them); a box confined to the border band
    # is a page-stack edge or finger whatever it looks like.
    from pipeline.book.blank_pages import central_sharp_fraction
    ink_delta = paper - float(np.median(gray[ys, xs]))
    box_sharp = central_sharp_fraction(gray[box[1]:box[3], box[0]:box[2]])
    if _is_paperish(gray) and \
            (ink_delta < _MIN_INK_DELTA or box_sharp < _MIN_BOX_SHARP or
             _in_border_band(box, w, h)):
        return _blank_page_result(
            gray, warnings,
            "No printed content found (blank page or scan artefacts); "
            "cropped to the paper.")

    kept_share = sum(c["area"] for c in comps) / float(total_ink_all)
    confidence = round(min(1.0, kept_share), 3)
    if area_ratio < 0.05:
        confidence = round(confidence * 0.5, 3)
        warnings.append("Content box covers under 5% of the scan; verify the crop.")

    # Paper boundary around the text — the margin stage uses it to rebuild
    # clean margins that preserve the text's placement on the physical page.
    page_box = _detect_page_box(gray, box, warnings)

    return ToolResult(
        stage="crop", tool_name="tight_text_crop",
        params={"crop_box": box, "page_box": page_box, "image_size": [w, h]},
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
