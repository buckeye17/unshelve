"""Rebuild clean page margins around the tightly-cropped text block.

The crop stage strips every page down to its ink. This stage puts the page
back: a synthetic paper-coloured canvas the size of the physical page
(taken from the crop stage's detected paper boundary), with the text block
placed where it sat on the original page. Full pages of one book therefore
come out with nearly identical margins, while short pages keep their
original layout — text floated to the top, centre, or bottom — and pages
that omit a header or footer keep the correspondingly larger margin.
"""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "vertical_placement",
        "type": "select",
        "label": "Vertical placement",
        "options": ["auto", "top", "center", "bottom"],
        "default": "auto",
    },
    {
        "name": "horizontal_placement",
        "type": "select",
        "label": "Horizontal placement",
        "options": ["center", "auto"],
        "default": "center",
    },
    {
        "name": "fallback_margin_pct",
        "type": "slider",
        "label": "Fallback margin (% of text width)",
        "min": 2, "max": 30, "step": 1, "default": 12,
    },
]

RESULT_SCHEMA: list[dict] = [
    {
        "name": "pad_px",
        "type": "box",
        "label": "Padding (px)",
        "components": ["Left", "Top", "Right", "Bottom"],
    },
]


def _fill_colour(image: np.ndarray) -> list[int]:
    """Median paper colour of *image* — the brightest-population pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = gray > thresh   # Otsu convention: foreground is strictly above
    if not mask.any():
        return [255, 255, 255]
    if image.ndim == 3:
        return [int(np.median(image[..., c][mask])) for c in range(image.shape[2])]
    v = int(np.median(gray[mask]))
    return [v, v, v]


def _crop_geometry(prior: dict, w: int, h: int, warnings: list[str]):
    """Whitespace between the text block and the paper edge, as
    [left, top, right, bottom] in current-image pixels — derived from the
    crop stage's text box and detected paper boundary; None if absent."""
    crop_params = prior.get("crop") or {}
    crop_box = crop_params.get("crop_box")
    page_box = crop_params.get("page_box")
    if not crop_box or not page_box:
        return None
    l, t, r, b = (float(v) for v in crop_box)
    L, T, R, B = (float(v) for v in page_box)
    if r - l <= 0 or b - t <= 0 or R - L <= 0 or B - T <= 0:
        return None

    # The incoming image is the cropped block (later stages preserve size);
    # if its size differs from the crop box, rescale the gaps to match.
    s = w / (r - l)
    if abs(s - h / (b - t)) > 0.05 * s:
        warnings.append("Image aspect no longer matches the crop box; "
                        "margins may be approximate.")
    gaps = [max(0.0, l - L) * s, max(0.0, t - T) * s,
            max(0.0, R - r) * s, max(0.0, B - b) * s]

    # A paper side that coincides with the scan border was clipped by the
    # scan — its measured gap is a lower bound. Borrow the opposite side's
    # gap when only one side is affected.
    img_w, img_h = (crop_params.get("image_size") or [None, None])
    if img_w is not None:
        clipped = [L <= 0, T <= 0, R >= img_w, B >= img_h]
        for side, opposite in ((0, 2), (2, 0), (1, 3), (3, 1)):
            if clipped[side] and not clipped[opposite] \
                    and gaps[side] < gaps[opposite]:
                gaps[side] = gaps[opposite]
                warnings.append("Paper is clipped by the scan on one side; "
                                "mirrored the opposite margin.")
    return gaps


def compute(image: np.ndarray, params: dict) -> ToolResult:
    v_mode = params.get("vertical_placement", "auto")
    h_mode = params.get("horizontal_placement", "center")
    fb = float(params.get("fallback_margin_pct", 12)) / 100.0
    prior = params.get("prior_transforms") or {}
    h, w = image.shape[:2]
    warnings: list[str] = []

    # A stored book design (written into the stage config by the margin
    # normalisation pass, pipeline.book.margins) wins over the per-page
    # placement below: it keeps every page of the book on one canvas.
    design = params.get("book_design")
    if design:
        from pipeline.book.margins import pads_for_page
        crop_params = prior.get("crop") or {}
        pad = pads_for_page(design, crop_params)
        if pad is not None:
            cb = crop_params["crop_box"]
            s = w / (cb[2] - cb[0])
            if abs(s - h / (cb[3] - cb[1])) > 0.05 * s:
                warnings.append("Image aspect no longer matches the crop "
                                "box; margins may be approximate.")
            return ToolResult(
                stage="margin", tool_name="reconstruct_margins",
                params={"pad_px": [int(round(p * s)) for p in pad],
                        "fill_rgb": _fill_colour(image)},
                confidence=0.9, warnings=warnings,
            )

    gaps = _crop_geometry(prior, w, h, warnings)
    fallback = round(fb * w)
    if gaps is None:
        gaps = [fallback] * 4
        warnings.append("No paper geometry from the crop stage; "
                        "using uniform fallback margins.")
        confidence = 0.35
    else:
        confidence = 0.9

    extra_h = gaps[0] + gaps[2]
    extra_v = gaps[1] + gaps[3]

    if h_mode == "center":
        pad_l = pad_r = extra_h / 2.0
    else:  # preserve the original horizontal position
        pad_l, pad_r = gaps[0], gaps[2]

    if v_mode == "auto":  # preserve the original vertical position
        pad_t, pad_b = gaps[1], gaps[3]
    elif v_mode == "top":
        pad_t = min(extra_v, fallback)
        pad_b = extra_v - pad_t
    elif v_mode == "bottom":
        pad_b = min(extra_v, fallback)
        pad_t = extra_v - pad_b
    else:  # center
        pad_t = pad_b = extra_v / 2.0

    pad = [int(round(p)) for p in (pad_l, pad_t, pad_r, pad_b)]
    return ToolResult(
        stage="margin", tool_name="reconstruct_margins",
        params={"pad_px": pad, "fill_rgb": _fill_colour(image)},
        confidence=confidence, warnings=warnings,
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    pad = result["params"].get("pad_px") or [0, 0, 0, 0]
    left, top, right, bottom = (max(0, int(v)) for v in pad)
    if not (left or top or right or bottom):
        return image
    fill = result["params"].get("fill_rgb") or [255, 255, 255]
    if image.ndim == 2:
        value = float(np.mean(fill))
    else:
        value = tuple(float(v) for v in fill[:image.shape[2]])
    return cv2.copyMakeBorder(image, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=value)


TOOL: ToolSpec = {
    "stage": "margin",
    "name": "reconstruct_margins",
    "display_name": "Reconstruct Margins",
    "about": "Gives all pages of the book the same size and margins. "
             "Turn it off only when the crop keeps the margins of the "
             "paper.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
