"""Binarise pages that are essentially black-and-white text.

compute() measures whether the page is "largely black and white": little
saturated colour, and a bimodal luminance histogram (paper and ink, few
midtones). Text pages binarise to crisp black-on-white (Sauvola, local
threshold); pages with photographs, halftones or colour are passed through
unchanged so their content survives. Near-blank pages binarise to clean
white. The decision is exposed as ``apply_binarization`` (0/1) for manual
override.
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
    },
    {
        "name": "window_size",
        "type": "slider",
        "label": "Window size (odd px)",
        "min": 11, "max": 101, "step": 10, "default": 41,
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


def _measure(image: np.ndarray) -> tuple[float, float, float]:
    """(colour_frac, midtone_frac, grey_std) on a downscaled copy."""
    h, w = image.shape[:2]
    s = min(1.0, _ANALYSIS_MAX_DIM / max(h, w))
    small = cv2.resize(image, (max(1, int(w * s)), max(1, int(h * s)))) \
        if s < 1.0 else image
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 \
        else small
    if small.ndim == 3:
        sat = small.max(axis=2).astype(np.int16) - small.min(axis=2)
        colour_frac = float((sat > _SATURATION_LEVEL).mean())
    else:
        colour_frac = 0.0
    # Midtones measured between the two Otsu classes' means, not around the
    # threshold itself: on a perfectly bimodal page Otsu can land ON a mode,
    # which would wrongly count that whole mode as midtone.
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark, light = gray[gray <= t], gray[gray > t]
    if dark.size == 0 or light.size == 0:
        midtone_frac = 0.0
    else:
        span = float(light.mean()) - float(dark.mean())
        lo = float(dark.mean()) + 0.3 * span
        hi = float(dark.mean()) + 0.7 * span
        midtone_frac = float(((gray > lo) & (gray < hi)).mean())
    return colour_frac, midtone_frac, float(gray.std())


def compute(image: np.ndarray, params: dict) -> ToolResult:
    midtone_limit = float(params.get("midtone_limit_pct", 15)) / 100.0
    window_size = int(params.get("window_size", 41))
    if window_size % 2 == 0:
        window_size += 1

    colour_frac, midtone_frac, grey_std = _measure(image)
    warnings: list[str] = []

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
                "window_size": window_size, "k": _SAUVOLA_K},
        confidence=confidence, warnings=warnings,
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    if not int(result["params"].get("apply_binarization", 0)):
        return image
    window_size = int(result["params"].get("window_size", 41))
    if window_size % 2 == 0:
        window_size += 1
    k = float(result["params"].get("k", _SAUVOLA_K))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 \
        else image.copy()
    binary = (gray > threshold_sauvola(gray, window_size=window_size, k=k)) \
        .astype(np.uint8) * 255
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


TOOL: ToolSpec = {
    "stage": "binarize",
    "name": "auto_binarize",
    "display_name": "Auto Binarize",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
