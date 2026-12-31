"""Binarise pages that are essentially black-and-white text.

compute() measures whether the page is "largely black and white": little
saturated colour, and a bimodal luminance histogram (paper and ink, few
midtones). Text pages binarise to crisp black-on-white (Sauvola, local
threshold); pages with photographs, halftones or colour are passed through
unchanged so their content survives. Near-blank pages binarise to clean
white. The decision is exposed as ``apply_binarization`` (0/1) for manual
override.

Yellow highlighter marks are preserved (optional): highlight pixels are
ignored by the colour/midtone tests so a highlighted text page still
binarises, and the highlighted regions are mapped to a clean light yellow
in the binarised output (the text inside stays black). With preservation
disabled, highlighting counts as colour again and such pages pass through
unbinarised.

A local threshold judges a spot by what is around it, so the inside of a thick
stroke, with nothing but stroke around it, reads as paper: large letters come
out hollow, grey ones above all. Such insides are found and filled (optional).
Engravings, whose dark parts look the same up close, are told from letters by
their many holes and left alone.
"""
from __future__ import annotations
import numpy as np
import cv2
from skimage.filters import threshold_sauvola

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "midtone_limit_pct",
        "type": "slider",
        "label": "Max midtone pixels (%)",
        "min": 2, "max": 40, "step": 1, "default": 15,
        "about": "A page with more grey than this stays as it is. Lower "
                 "it when photographs come out black and white, raise it "
                 "when plain pages of text stay grey.",
    },
    {
        "name": "window_size",
        "type": "slider",
        "label": "Window size (odd px)",
        "min": 11, "max": 101, "step": 10, "default": 41,
        "about": "How far around a stroke its paper is judged by. Raise "
                 "it, up to 101, when large letters or dark areas still "
                 "come out hollow; lower it when shadows turn black.",
    },
    {
        "name": "fill_letters",
        "type": "checkbox",
        "label": "Fill large letters",
        "default": True,
        "about": "Fill the thick strokes of large letters, grey ones too, "
                 "where only their outline would be left. Turn it off when "
                 "grey areas of drawings turn black.",
    },
    {
        "name": "preserve_highlights",
        "type": "checkbox",
        "label": "Preserve yellow highlighting",
        "default": True,
        "about": "Keep yellow marker yellow. Without it a marked page "
                 "stays in colour as a whole.",
    },
]

RESULT_SCHEMA: list[dict] = [
    {
        "name": "apply_binarization",
        "type": "slider",
        "label": "Binarise (0 = keep, 1 = apply)",
        "min": 0, "max": 1, "step": 1, "default": 0,
    },
]

# A page counts as "largely black and white" when saturated colour is rare
# and few pixels sit between the ink and paper tones (bimodal histogram).
_MAX_COLOUR_FRAC = 0.05
_SATURATION_LEVEL = 60       # uint8 max(RGB)-min(RGB); cream paper stays ~40
_BLANK_STD = 10.0            # near-constant page → binarise to clean white
_ANALYSIS_MAX_DIM = 1200
_SAUVOLA_K = 0.2

# Yellow highlighter, measured on real scans: OpenCV HSV hue ≈ 37-41
# (chartreuse marker), saturation 55-100 (cream paper stays under ~30),
# bright. The range below covers it with margin while excluding paper.
_HL_HUE = (25, 50)
_HL_MIN_SAT = 45
_HL_MIN_VAL = 150
_HIGHLIGHT_RGB = (255, 249, 196)   # clean light yellow in the binarised output

# The inside of a thick stroke, in pixels of the finished page (3508 high) and
# as measured on 13 books: from the outline to the inside of a grey letter it
# is 0.17 to 0.28 of the way to the paper, to the open part of an "e" or "o"
# that the scan has blurred shut, more than 0.4.
_STROKE_LEVEL = 0.88         # of the paper around it; anything darker is print
_STROKE_RADIUS = (8, 40)     # body text has about 5; more is a tinted box
_MIN_CONTRAST = 0.16         # of the inside to the paper; show-through has less
_INSIDE_MAX = 0.35           # the way from the outline to the paper, at most
_INSIDE_MAX_DARKEST = 0.55   # the same from the darkest print beside it, which
                             # is far darker where black text is on a grey box
_MIN_OUTLINED = 0.25         # share of the edge that is ink; a shadow has none
_MIN_INSIDE_PX = 6
_MIN_SHAPE_OUTLINED = 0.8    # share of a whole letter's edge that is ink: 0.9
                             # and more for letters, 0.6 for a smudge
_MAX_HOLES = 12              # in a piece of a shape as long as it is high: 2 in
                             # letters, 5 in ornate blackletter, 148 in an
                             # engraving and 34 in one of half the size
_MIN_HOLE_PX = 30            # anything smaller is a speck


def _hollow_insides(gray: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """Boolean mask of what *ink* leaves out inside the thick strokes of large
    letters. Everything else stays out of it: the open parts of letters,
    tinted boxes, engravings, shadows and print that shows through."""
    h, w = gray.shape
    found = np.zeros_like(ink)
    small = cv2.resize(gray, (max(1, w // 8), max(1, h // 8)),
                       interpolation=cv2.INTER_AREA)
    paper = cv2.medianBlur(
        cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)),
        21)
    paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)
    soft = cv2.medianBlur(gray, 5)
    dark = soft < paper * _STROKE_LEVEL
    depth = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 3)
    left_out = dark & ~ink
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        left_out.astype(np.uint8), connectivity=4)
    inside = left_out & (depth >= 4)        # away from the blurred edge
    counts = np.bincount(labels[inside], minlength=n)
    around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for i in np.flatnonzero(counts >= _MIN_INSIDE_PX):
        x, y, bw, bh = stats[i][:4]
        part = np.s_[max(0, y - 6):y + bh + 6, max(0, x - 6):x + bw + 6]
        hole = labels[part] == i
        if not _STROKE_RADIUS[0] <= depth[part][hole].max() \
                <= _STROKE_RADIUS[1]:
            continue
        ring = (cv2.dilate(hole.astype(np.uint8), around) > 0) & ~hole
        outline = gray[part][ring & ink[part]]
        if outline.size < _MIN_OUTLINED * ring.sum():
            continue
        own = float(np.median(gray[part][hole & inside[part]]))
        white = float(np.median(paper[part][hole]))
        if white - own < _MIN_CONTRAST * white:
            continue
        darkest, usual = np.percentile(outline, (10, 50))
        if own - usual > _INSIDE_MAX * (white - usual) \
                or own - darkest > _INSIDE_MAX_DARKEST * (white - darkest):
            continue
        # Half-way to the paper is where the edge of the stroke is
        found[part] |= hole & (soft[part] < (own + white) / 2)
    return found & _letters(dark | ink, ink, found) if found.any() else found


def _letters(shapes: np.ndarray, ink: np.ndarray,
             found: np.ndarray) -> np.ndarray:
    """Boolean mask of those *shapes* with something *found* in them that can
    be letters: with ink almost all around, as print has and a smudge has not,
    and without the many holes of an engraving."""
    keep = np.zeros_like(ink)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        shapes.astype(np.uint8), connectivity=8)
    near = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    for i in np.unique(labels[found]):
        x, y, w, h = stats[i][:4]
        part = np.s_[y:y + h, x:x + w]
        shape = np.pad(labels[part] == i, 1).astype(np.uint8)
        edge = (shape > cv2.erode(shape, np.ones((3, 3), np.uint8))
                )[1:-1, 1:-1]
        if near[part][edge].mean() < _MIN_SHAPE_OUTLINED:
            continue
        # Letters that touch have more holes together, but are longer too
        if _holes(shape) * min(w, h) <= _MAX_HOLES * max(w, h):
            keep[part] |= labels[part] == i
    return keep


def _holes(shape: np.ndarray) -> int:
    """How many holes *shape* (0 and 1) has, specks aside."""
    outlines, nested = cv2.findContours(shape, cv2.RETR_CCOMP,
                                        cv2.CHAIN_APPROX_NONE)
    return sum(1 for outline, (*_, outer) in zip(outlines, nested[0])
               if outer >= 0 and cv2.contourArea(outline) >= _MIN_HOLE_PX)


def _highlight_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of yellow-highlighter pixels (RGB input)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 0] >= _HL_HUE[0]) & (hsv[..., 0] <= _HL_HUE[1])
            & (hsv[..., 1] >= _HL_MIN_SAT) & (hsv[..., 2] >= _HL_MIN_VAL))
    return mask


def _measure(image: np.ndarray,
             preserve_highlights: bool) -> tuple[float, float, float, float]:
    """(colour_frac, midtone_frac, grey_std, highlight_frac) on a downscaled
    copy. With *preserve_highlights*, highlighter pixels are excluded from
    every metric so a highlighted text page still reads as black-and-white."""
    h, w = image.shape[:2]
    s = min(1.0, _ANALYSIS_MAX_DIM / max(h, w))
    small = cv2.resize(image, (max(1, int(w * s)), max(1, int(h * s)))) \
        if s < 1.0 else image
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 \
        else small

    highlight_frac = 0.0
    keep = np.ones(gray.shape, dtype=bool)
    if small.ndim == 3:
        hl = _highlight_mask(small)
        highlight_frac = float(hl.mean())
        if preserve_highlights:
            keep = ~hl
        sat = small.max(axis=2).astype(np.int16) - small.min(axis=2)
        colour_frac = float((sat[keep] > _SATURATION_LEVEL).mean()) \
            if keep.any() else 0.0
    else:
        colour_frac = 0.0

    grays = gray[keep] if keep.any() else gray.reshape(-1)
    # Midtones measured between the two Otsu classes' means, not around the
    # threshold itself: on a perfectly bimodal page Otsu can land ON a mode,
    # which would wrongly count that whole mode as midtone.
    t, _ = cv2.threshold(grays, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark, light = grays[grays <= t], grays[grays > t]
    if dark.size == 0 or light.size == 0:
        midtone_frac = 0.0
    else:
        span = float(light.mean()) - float(dark.mean())
        lo = float(dark.mean()) + 0.3 * span
        hi = float(dark.mean()) + 0.7 * span
        midtone_frac = float(((grays > lo) & (grays < hi)).mean())
    return colour_frac, midtone_frac, float(grays.std()), highlight_frac


def compute(image: np.ndarray, params: dict) -> ToolResult:
    midtone_limit = float(params.get("midtone_limit_pct", 15)) / 100.0
    window_size = int(params.get("window_size", 41))
    if window_size % 2 == 0:
        window_size += 1
    preserve = bool(params.get("preserve_highlights", True))
    fill = bool(params.get("fill_letters", True))

    if ((params.get("prior_transforms") or {}).get("crop") or {}).get("blank"):
        # Bare paper: only shading and show-through are left to clean away
        return ToolResult(
            stage="binarize", tool_name="auto_binarize",
            params={"apply_binarization": 1, "blank": True,
                    "window_size": window_size, "k": _SAUVOLA_K,
                    "fill_letters": fill,
                    "preserve_highlights": preserve},
            confidence=0.9, warnings=["Blank page: shown as clean white."],
        )

    colour_frac, midtone_frac, grey_std, highlight_frac = \
        _measure(image, preserve)
    warnings: list[str] = []
    if preserve and highlight_frac >= 0.005:
        warnings.append(
            f"Yellow highlighting preserved ({highlight_frac:.0%} of the page).")

    if grey_std < _BLANK_STD:
        apply_bin = True        # near-blank page → clean white
        confidence = 0.9
    else:
        colour_ok = colour_frac < _MAX_COLOUR_FRAC
        midtone_ok = midtone_frac < midtone_limit
        apply_bin = colour_ok and midtone_ok
        # Confidence from the distance to the nearest decision boundary
        margins = [abs(colour_frac - _MAX_COLOUR_FRAC) / _MAX_COLOUR_FRAC,
                   abs(midtone_frac - midtone_limit) / midtone_limit]
        confidence = round(min(1.0, 0.5 + 0.5 * min(margins)), 3)
        if not apply_bin:
            if not colour_ok:
                warnings.append("Colour content detected; binarisation skipped.")
            else:
                warnings.append("Halftone/photographic content detected; "
                                "binarisation skipped.")

    return ToolResult(
        stage="binarize", tool_name="auto_binarize",
        params={"apply_binarization": int(apply_bin),
                "window_size": window_size, "k": _SAUVOLA_K,
                "fill_letters": fill,
                "preserve_highlights": preserve},
        confidence=confidence, warnings=warnings,
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    if not int(result["params"].get("apply_binarization", 0)):
        return image
    if result["params"].get("blank"):
        return np.full_like(image, 255)
    window_size = int(result["params"].get("window_size", 41))
    if window_size % 2 == 0:
        window_size += 1
    k = float(result["params"].get("k", _SAUVOLA_K))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 \
        else image.copy()
    ink = gray <= threshold_sauvola(gray, window_size=window_size, k=k)
    if result["params"].get("fill_letters", True):
        ink |= _hollow_insides(gray, ink)
    binary = np.where(ink, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    if result["params"].get("preserve_highlights", True) and image.ndim == 3:
        # Map highlighted paper to a clean light yellow; the text inside a
        # highlight stays black. Close small gaps so strokes read as solid
        # bands rather than speckle.
        hl = _highlight_mask(image).astype(np.uint8)
        hl = cv2.morphologyEx(hl, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        out[(hl > 0) & (binary == 255)] = _HIGHLIGHT_RGB
    return out


TOOL: ToolSpec = {
    "stage": "binarize",
    "name": "auto_binarize",
    "display_name": "Auto Binarize",
    "about": "Makes pages of text black on white and leaves pages with "
             "photographs or colour as they are. Turn it off when greys "
             "or colours matter throughout.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
