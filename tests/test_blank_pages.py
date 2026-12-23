"""Unit tests for pipeline.book.blank_pages (no GPU / EasyOCR needed:
the detector gate is injected)."""
from __future__ import annotations

import numpy as np
import cv2
import pytest

from pipeline.book.blank_pages import (
    central_sharp_fraction, detect_blank, blank_entries,
    _SHARP_CONTENT, SHARP_BLANK,
)


# ── Synthetic pages ────────────────────────────────────────────────────────────

def _paper(h=1200, w=900, level=225) -> np.ndarray:
    rng = np.random.default_rng(42)
    page = np.full((h, w), level, np.float32)
    page += rng.normal(0, 2.0, (h, w)).astype(np.float32)   # paper grain
    return page


def _as_rgb(gray: np.ndarray) -> np.ndarray:
    g = np.clip(gray, 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _print_text(page: np.ndarray, rows=24) -> np.ndarray:
    """Stamp crisp black text-like line blocks (sharp edges, like print)."""
    out = page.copy()
    h, w = out.shape
    y = int(0.12 * h)
    line_h = max(6, h // 90)
    for _ in range(rows):
        for x0, x1 in ((0.15, 0.45), (0.5, 0.85)):
            out[y:y + line_h, int(x0 * w):int(x1 * w)] = 30
        y += int(2.2 * line_h)
    return out


def _show_through(page: np.ndarray) -> np.ndarray:
    """Stamp faint, blurred mirrored-text blobs (like ink show-through)."""
    out = page.copy()
    h, w = out.shape
    ghost = np.zeros((h, w), np.float32)
    y = int(0.15 * h)
    line_h = max(6, h // 80)
    for _ in range(20):
        ghost[y:y + line_h, int(0.2 * w):int(0.8 * w)] = 35.0   # Δ35 below paper
        y += int(2.4 * line_h)
    ghost = cv2.GaussianBlur(ghost, (31, 31), 8)   # heavily blurred by paper
    return out - ghost


BLANK = _as_rgb(_paper())
BLANK_SHOW_THROUGH = _as_rgb(_show_through(_paper()))
TEXT_PAGE = _as_rgb(_print_text(_paper()))


# ── Sharpness feature ──────────────────────────────────────────────────────────

def test_sharp_fraction_separates_print_from_show_through():
    assert central_sharp_fraction(BLANK) < SHARP_BLANK
    assert central_sharp_fraction(BLANK_SHOW_THROUGH) < SHARP_BLANK
    assert central_sharp_fraction(TEXT_PAGE) >= _SHARP_CONTENT


# ── Decision logic (detector injected) ─────────────────────────────────────────

def test_text_page_is_content_without_detector_call():
    calls = []
    d = detect_blank(TEXT_PAGE, box_counter=lambda img: calls.append(1) or 99)
    assert d["detected_blank"] is False
    assert not calls            # classical shortcut: detector never invoked
    assert d["confidence"] >= 0.9


def test_show_through_page_is_blank_when_detector_finds_nothing():
    d = detect_blank(BLANK_SHOW_THROUGH, box_counter=lambda img: 0)
    assert d["detected_blank"] is True
    assert d["confidence"] >= 0.9
    assert d["text_boxes"] == 0


def test_sparse_content_rescued_by_detector():
    # A page too faint/sparse for the classical signal, but CRAFT sees text
    d = detect_blank(BLANK_SHOW_THROUGH, box_counter=lambda img: 1)
    assert d["detected_blank"] is False
    assert d["text_boxes"] == 1


def test_detector_unavailable_falls_back_to_classical():
    d = detect_blank(BLANK, box_counter=lambda img: -1)
    assert d["detected_blank"] is True
    assert d["confidence"] < 0.9        # reduced confidence without the gate
    d = detect_blank(TEXT_PAGE, box_counter=lambda img: -1)
    assert d["detected_blank"] is False


# ── Book pass and caching ──────────────────────────────────────────────────────

def test_blank_entries_caches_per_page(tmp_path, monkeypatch):
    from PIL import Image
    img_dir = tmp_path
    Image.fromarray(BLANK).save(img_dir / "p1.png")
    Image.fromarray(TEXT_PAGE).save(img_dir / "p2.png")

    import pipeline.book.blank_pages as bp
    calls = []
    real = bp.detect_blank
    monkeypatch.setattr(bp, "detect_blank",
                        lambda image: calls.append(1) or real(image, box_counter=lambda i: 0))

    pages = [{"index": 0, "filename": "p1.png"},
             {"index": 1, "filename": "p2.png"},
             {"index": 2, "filename": "missing.png"}]
    entries = bp.blank_entries(tmp_path, pages)
    assert [e["detected_blank"] for e in entries] == [True, False, None]
    assert len(calls) == 2

    # Second run: served from the cache, no new detect calls
    entries2 = bp.blank_entries(tmp_path, pages)
    assert entries2[:2] == entries[:2]
    assert len(calls) == 2


# ── Export portrayal: the white canvas ─────────────────────────────────────────

def _page(index, scale=None, is_blank=False):
    tf = {}
    if scale:
        tf["scale"] = {"tool": "uniform_scale",
                       "params": {"target_width_px": scale[0],
                                  "target_height_px": scale[1]}}
    return {"index": index, "filename": f"p{index}.png",
            "transforms": tf, "is_blank": is_blank}


def test_blank_canvas_size_is_book_median_of_nonblank_pages():
    from pipeline.book.blank_pages import blank_canvas_size
    pages = [_page(0, scale=(2400, 3400)),
             _page(1, scale=(2402, 3398)),
             _page(2, scale=(2398, 3402)),
             # The blank itself may carry stale pre-acceptance geometry —
             # it must not vote on the canvas.
             _page(3, scale=(900, 900), is_blank=True)]
    assert blank_canvas_size(pages) == (2400, 3400)


def test_blank_canvas_size_falls_back_without_geometry():
    from pipeline.book.blank_pages import blank_canvas_size, _FALLBACK_CANVAS
    assert blank_canvas_size([_page(0), _page(1, is_blank=True)]) \
        == _FALLBACK_CANVAS


def test_blank_canvas_is_pure_white_at_book_size():
    from pipeline.book.blank_pages import blank_canvas
    pages = [_page(0, scale=(200, 300)), _page(1, is_blank=True)]
    canvas = blank_canvas(pages)
    assert canvas.shape == (300, 200, 3)
    assert canvas.min() == 255


def test_editor_portrays_accepted_blank_as_export_white(tmp_path):
    """Every processed-style editor view of an accepted blank is the same
    white canvas the page exports as (raw view keeps the scan)."""
    from callbacks.editor_callbacks import _get_image_src
    import base64, io
    from PIL import Image

    pages = [_page(0, scale=(200, 300)), _page(1, is_blank=True)]
    project = {"input_dir": str(tmp_path), "pages": pages,
               "stage_configs": []}
    for mode in ("processed", "diff", "stage:crop"):
        src = _get_image_src(project, pages[1], mode)
        assert src and src.startswith("data:image/")
        data = base64.b64decode(src.split(",", 1)[1])
        img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        assert img.shape == (300, 200, 3)
        assert img.min() >= 250    # JPEG-encoded pure white


def test_crop_blank_guard_on_show_through(tmp_path):
    """The crop stage itself must fall back to the paper box on a
    show-through-only page instead of cropping to the ghost text."""
    from pipeline.stages.crop.tight_text_crop import compute
    res = compute(BLANK_SHOW_THROUGH, {})
    assert any("blank" in w.lower() or "No content" in w
               for w in res["warnings"])


def test_crop_keeps_sparse_real_text(tmp_path):
    """A page whose only content is one crisp printed title line (a
    half-title) must NOT be blanked by the crop guard.  The line is dashed
    word blocks, like real glyphs: sharp edges and paper between words."""
    page = _paper()
    h, w = page.shape
    line_h = max(8, h // 70)
    y = int(0.4 * h)
    x = int(0.3 * w)
    while x < int(0.7 * w):
        page[y:y + line_h, x:x + 40] = 30          # a "word"
        x += 55
    res = compute_crop(_as_rgb(page))
    assert not any("blank" in w.lower() for w in res["warnings"])
    l, t, r, b = res["params"]["crop_box"]
    assert t <= y and b >= y + line_h


def test_page_cropped_as_blank_comes_out_white():
    """Show-through used to be drawn as black specks on blank pages."""
    from pipeline.registry import get_tool
    crop = compute_crop(BLANK_SHOW_THROUGH)
    assert crop["params"]["blank"]
    tool = get_tool("binarize", "auto_binarize")
    result = tool["compute"](BLANK_SHOW_THROUGH, {
        "prior_transforms": {"crop": crop["params"]}})
    assert (tool["apply"](BLANK_SHOW_THROUGH, result) == 255).all()


def test_disputed_blank_is_reviewed():
    from pipeline.book.review import all_reasons
    page = {"index": 0, "detected_blank": False, "blank_confidence": 0.95,
            "transforms": {"crop": {"confidence": 0.9,
                                    "params": {"blank": True}}}}
    assert "check crop" in all_reasons(page)
    page["detected_blank"] = True
    assert "check crop" not in all_reasons(page)


def compute_crop(image):
    from pipeline.stages.crop.tight_text_crop import compute
    return compute(image, {})
