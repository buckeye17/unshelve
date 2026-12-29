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
                 "it, up to 101, when large or grey letters come out "
                 "hollow; lower it when shadows turn black.",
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

    if ((params.get("prior_transforms") or {}).get("crop") or {}).get("blank"):
        # Bare paper: only shading and show-through are left to clean away
        return ToolResult(
            stage="binarize", tool_name="auto_binarize",
            params={"apply_binarization": 1, "blank": True,
                    "window_size": window_size, "k": _SAUVOLA_K,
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
    binary = (gray > threshold_sauvola(gray, window_size=window_size, k=k)) \
        .astype(np.uint8) * 255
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
