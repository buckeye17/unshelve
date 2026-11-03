"""Blank-page detection — book-level pass.

Not a registry stage: blankness is a per-scan property of the raw page
(decided before any cropping), surfaced to the user as a *suggestion*
(``detected_blank``) that they can accept into the manual ``is_blank``
flag.  Like the page-number pass, it runs once after a batch over the
whole book (see runner.process_all) inside the persistent verify worker
process, where the EasyOCR reader is already warm on the GPU.

Why not thresholds on brightness: blank pages in real scans carry
show-through (ink bleeding through from the reverse side), stains and
scanner shadows, which can be darker than the Δ-to-paper thresholds any
brightness test can safely use, while genuine content can be a single
faint half-title line.  Two signals separate them reliably:

1. Sharpness — print has crisp, high-gradient edges; show-through is
   blurred by the paper.  The fraction of strong-gradient pixels in the
   central region of a normalised-size grayscale is near zero for every
   blank page and high for any full text page (measured over the sample
   library: blanks ≤ ~0.01 — fingers in frame included — and ordinary
   text pages ≥ ~0.05).
2. Text detection — for the ambiguous low-sharpness band (sparse pages:
   half-titles, section dividers vs. blanks with a hand in frame), the
   EasyOCR CRAFT detector finds zero text boxes on every blank page
   (it ignores show-through) and at least one on every content page.

Pages with sharpness above _SHARP_CONTENT are declared content outright;
everything below goes through the detector.  Blank pages are rare, so
the GPU cost is a handful of ~100 ms detections per book.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Feature scale: analysis runs on a grayscale resized to this max dimension,
# so gradient magnitudes are comparable across scan resolutions.
_FEATURE_DIM = 800
# Central region analysed for sharpness: excludes the outer 10% per side,
# where scanner-bed borders, page edges and (most of) holding fingers live.
_CENTRAL_FRAC = 0.10
# Sobel magnitude above this counts as a "sharp" (print-like) edge pixel.
_SHARP_MAG = 120.0
# Sharp-pixel fraction at or above this is unambiguous content: measured
# minimum for real content is ~0.026 (a section-divider page); blank pages
# including fingers in frame measure ≤ ~0.012.
_SHARP_CONTENT = 0.02
# Below this the classical signal alone already says blank; between the two
# the CRAFT verdict decides with slightly lower confidence.
_SHARP_BLANK = 0.01

# CRAFT gate: detector input size and box filters. Boxes smaller than these
# fractions, or whose centre sits in the border band, are scan artefacts.
# CRAFT occasionally fires on strong show-through too, so each surviving box
# must itself contain sharp edges: measured on the sample library, real text
# boxes have a sharp-pixel fraction ≥ ~0.17 while show-through boxes measure
# exactly 0.0 (their Sobel magnitudes peak below ~65).
_DETECT_DIM = 1280
_BOX_MIN_H_FRAC = 0.008
_BOX_MIN_W_FRAC = 0.01
_BOX_BORDER_X_FRAC = 0.06
_BOX_BORDER_Y_FRAC = 0.04
_BOX_MIN_SHARP = 0.02


def _to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def _resized(gray: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = gray.shape[:2]
    s = max_dim / max(h, w)
    if s >= 1.0:
        return gray
    return cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))),
                      interpolation=cv2.INTER_AREA)


def central_sharp_fraction(image: np.ndarray) -> float:
    """Fraction of strong-gradient pixels in the central region of the
    normalised-size grayscale — the print-sharpness signal."""
    gray = _resized(_to_gray(image), _FEATURE_DIM)
    h, w = gray.shape
    gray = gray[int(_CENTRAL_FRAC * h):int((1 - _CENTRAL_FRAC) * h),
                int(_CENTRAL_FRAC * w):int((1 - _CENTRAL_FRAC) * w)]
    if gray.size == 0:
        return 0.0
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return float((cv2.magnitude(gx, gy) > _SHARP_MAG).mean())


def _box_sharp(gray: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> float:
    region = gray[max(0, y0):y1, max(0, x0):x1]
    if region.size == 0:
        return 0.0
    region = cv2.GaussianBlur(region, (3, 3), 0)
    gx = cv2.Sobel(region, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(region, cv2.CV_32F, 0, 1)
    return float((cv2.magnitude(gx, gy) > _SHARP_MAG).mean())


def text_box_count(image: np.ndarray) -> int:
    """Number of plausible text boxes CRAFT finds on the page: solid-size
    boxes whose centre is clear of the border band (page-edge shadows and
    scanner artefacts detect as slivers along the border, if at all) and
    whose interior holds sharp edges (print, not show-through)."""
    from pipeline.book.page_numbers import _load_reader
    gray = _resized(_to_gray(image), _DETECT_DIM)
    h, w = gray.shape
    try:
        horizontal, _free = _load_reader().detect(gray)
        boxes = horizontal[0] if horizontal else []
    except Exception:
        return -1   # detector unavailable: caller falls back to classical
    count = 0
    for x0, x1, y0, y1 in boxes:
        if (y1 - y0) < _BOX_MIN_H_FRAC * h or (x1 - x0) < _BOX_MIN_W_FRAC * w:
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if not (_BOX_BORDER_X_FRAC * w <= cx <= (1 - _BOX_BORDER_X_FRAC) * w
                and _BOX_BORDER_Y_FRAC * h <= cy <= (1 - _BOX_BORDER_Y_FRAC) * h):
            continue
        if _box_sharp(gray, int(x0), int(x1), int(y0), int(y1)) < _BOX_MIN_SHARP:
            continue
        count += 1
    return count


def detect_blank(image: np.ndarray, box_counter=text_box_count) -> dict:
    """Classify one raw page scan.

    Returns {"detected_blank": bool, "confidence": float,
             "sharp": float, "text_boxes": int | None}.
    *box_counter* is injectable for tests (and returns -1 when the
    detector cannot run, which falls back to the classical signal alone).
    """
    sharp = central_sharp_fraction(image)
    if sharp >= _SHARP_CONTENT:
        return {"detected_blank": False, "confidence": 0.95,
                "sharp": round(sharp, 5), "text_boxes": None}

    boxes = box_counter(image)
    if boxes < 0:
        # No detector: classical verdict only, at reduced confidence.
        return {"detected_blank": sharp < _SHARP_BLANK, "confidence": 0.6,
                "sharp": round(sharp, 5), "text_boxes": None}
    if boxes == 0:
        conf = 0.9 if sharp < _SHARP_BLANK else 0.7
        return {"detected_blank": True, "confidence": conf,
                "sharp": round(sharp, 5), "text_boxes": 0}
    return {"detected_blank": False, "confidence": 0.9,
            "sharp": round(sharp, 5), "text_boxes": int(boxes)}


# ── Export portrayal of an accepted blank ──────────────────────────────────────

# Fallback canvas when no page carries scale geometry yet: A4 at 300 DPI,
# the scale stage's own default target.
_FALLBACK_CANVAS = (2480, 3508)


def blank_canvas_size(pages: list[dict]) -> tuple[int, int]:
    """(width, height) of the white canvas an accepted blank page becomes
    at export: the book's final processed page size, i.e. the median of
    the non-blank pages' scale targets."""
    import statistics
    from pipeline.book.margins import stage_params
    ws, hs = [], []
    for page in pages:
        if page.get("is_blank"):
            continue
        params = stage_params(page.get("transforms") or {}, "scale")
        w, h = params.get("target_width_px"), params.get("target_height_px")
        if w and h:
            ws.append(int(w))
            hs.append(int(h))
    if not ws:
        return _FALLBACK_CANVAS
    return round(statistics.median(ws)), round(statistics.median(hs))


def blank_canvas(pages: list[dict]) -> np.ndarray:
    """The image an accepted blank page exports as: clean white at the
    book's final page size. The UI previews use the same image, so a
    blank page looks identical in the app and in the export."""
    w, h = blank_canvas_size(pages)
    return np.full((h, w, 3), 255, dtype=np.uint8)


# ── Book pass over the raw scans ───────────────────────────────────────────────

def _cached_or_detect(cache, img_dir: Path, filename: str) -> dict | None:
    """Blank verdict for one page, reusing the per-page JSON unless the raw
    scan is newer than it. None when the raw image cannot be read."""
    raw_path = img_dir / filename
    if not raw_path.exists():
        return None
    mtime = raw_path.stat().st_mtime
    data = cache.load_blank(filename)
    if data is not None and data.get("mtime") == mtime:
        return data
    try:
        from store.cache import load_image
        image = load_image(raw_path)
    except Exception:
        return None
    data = {**detect_blank(image), "mtime": mtime}
    cache.save_blank(filename, data)
    return data


def blank_entries(input_dir: str | Path, pages: list[dict],
                  progress=None) -> list[dict]:
    """Detect (cached) blank pages for *pages* (dicts with "index" and
    "filename").  Returns one entry per page:
    {"index", "detected_blank", "confidence"}.

    *progress* is called with the count of pages done so far.
    """
    from store.cache import ImageCache
    from config import images_dir

    input_dir = Path(input_dir)
    img_dir = images_dir(input_dir)
    cache = ImageCache(input_dir / ".unshelve")
    entries: list[dict] = []
    for k, page in enumerate(pages):
        data = _cached_or_detect(cache, img_dir, page["filename"]) or {}
        entries.append({
            "index": page["index"],
            "detected_blank": data.get("detected_blank"),
            "confidence": data.get("confidence"),
        })
        if progress:
            progress(k + 1)
    return entries
