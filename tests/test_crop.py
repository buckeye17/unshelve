"""Prove the crop tools find the page (or its printed content) in the
scenarios each is designed for:

* Edge Profile Crop — a page surrounded by a dark scanner-bed border.
* Page Outline Crop — the same, plus tilted/keystoned camera captures,
  which it corrects with a perspective warp.
* Text Region Crop — a full-frame page trimmed to its printed content.

All tools must also behave safely on a blank page (no phantom crops).
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_cv_orientation import make_text_page


PAGE_W, PAGE_H = 440, 380
OFF_X, OFF_Y = 80, 60


def make_scan_with_border(bg: int = 45) -> np.ndarray:
    """Text page pasted onto a larger dark canvas, mimicking a flatbed scan
    where the lid/bed shows around the page."""
    canvas = np.full((500, 600, 3), bg, dtype=np.uint8)
    page = make_text_page(width=PAGE_W, height=PAGE_H, word_len=(40, 90))
    canvas[OFF_Y:OFF_Y + PAGE_H, OFF_X:OFF_X + PAGE_W] = page
    return canvas


def make_tilted_page(corners: np.ndarray, bg: int = 45) -> np.ndarray:
    """Bright page-coloured quadrilateral on a dark canvas (camera capture
    of a page seen at an angle)."""
    canvas = np.full((500, 600, 3), bg, dtype=np.uint8)
    import cv2
    cv2.fillPoly(canvas, [corners.astype(np.int32)], (235, 235, 235))
    return canvas


def test_edge_profile_finds_page_on_dark_border():
    from pipeline.registry import get_tool

    tool = get_tool("crop", "edge_profile_crop")
    scan = make_scan_with_border()
    result = tool["compute"](scan, {"padding_px": 0})
    left, top, right, bottom = result["params"]["crop_box"]

    expected = [OFF_X, OFF_Y, OFF_X + PAGE_W, OFF_Y + PAGE_H]
    for got, want in zip((left, top, right, bottom), expected):
        assert abs(got - want) <= 12, \
            f"crop_box {result['params']['crop_box']} vs page bounds {expected}"
    assert result["confidence"] > 0.5

    cropped = tool["apply"](scan, result)
    assert abs(cropped.shape[0] - PAGE_H) <= 24
    assert abs(cropped.shape[1] - PAGE_W) <= 24


def test_page_quad_finds_axis_aligned_page():
    from pipeline.registry import get_tool

    tool = get_tool("crop", "page_quad_crop")
    scan = make_scan_with_border()
    result = tool["compute"](scan, {"padding_px": 0})
    quad = np.array(result["params"]["page_quad"]).reshape(4, 2)

    expected = np.array([
        [OFF_X, OFF_Y],
        [OFF_X + PAGE_W, OFF_Y],
        [OFF_X + PAGE_W, OFF_Y + PAGE_H],
        [OFF_X, OFF_Y + PAGE_H],
    ])
    assert np.abs(quad - expected).max() <= 12, \
        f"page_quad {quad.tolist()} vs page corners {expected.tolist()}"
    assert result["confidence"] > 0.4


def test_page_quad_corrects_perspective():
    from pipeline.registry import get_tool

    tool = get_tool("crop", "page_quad_crop")
    corners = np.array([[100, 80], [500, 60], [520, 420], [90, 430]])
    scan = make_tilted_page(corners)
    result = tool["compute"](scan, {"padding_px": 0})
    quad = np.array(result["params"]["page_quad"]).reshape(4, 2)

    assert np.abs(quad - corners).max() <= 15, \
        f"page_quad {quad.tolist()} vs drawn corners {corners.tolist()}"

    # The warp straightens the page: output dims match the longest edges
    warped = tool["apply"](scan, result)
    exp_w = max(np.linalg.norm(corners[1] - corners[0]),
                np.linalg.norm(corners[2] - corners[3]))
    exp_h = max(np.linalg.norm(corners[3] - corners[0]),
                np.linalg.norm(corners[2] - corners[1]))
    assert abs(warped.shape[1] - exp_w) <= 20
    assert abs(warped.shape[0] - exp_h) <= 20


def test_text_region_crop_trims_to_content():
    from pipeline.registry import get_tool

    tool = get_tool("crop", "text_region_crop")
    page = make_text_page(width=500, height=400, word_len=(40, 90))
    result = tool["compute"](page, {"margin_px": 0})
    left, top, right, bottom = result["params"]["crop_box"]

    # make_text_page draws word blocks in x ∈ [30, 470), lines at
    # y = 40, 64, … < 360 (blocks 8 px tall → content ends by y ≈ 360)
    assert abs(left - 30) <= 12
    assert abs(top - 40) <= 12
    assert abs(right - 470) <= 12
    assert abs(bottom - 360) <= 14
    assert result["confidence"] > 0.5


def test_text_region_margin_expands_box():
    from pipeline.registry import get_tool

    tool = get_tool("crop", "text_region_crop")
    page = make_text_page(width=500, height=400, word_len=(40, 90))
    tight = tool["compute"](page, {"margin_px": 0})["params"]["crop_box"]
    roomy = tool["compute"](page, {"margin_px": 30})["params"]["crop_box"]

    assert roomy[0] == max(0, tight[0] - 30)
    assert roomy[1] == max(0, tight[1] - 30)
    assert roomy[2] == min(500, tight[2] + 30)
    assert roomy[3] == min(400, tight[3] + 30)


def ink_bbox(page: np.ndarray) -> tuple[int, int, int, int]:
    """Ground-truth (left, top, right, bottom) of the dark ink pixels."""
    mask = page[..., 0] < 128
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def test_tight_text_crop_is_pixel_tight():
    """The whole point of this tool: the box hugs the ink so uniform margins
    can be re-introduced downstream. Each edge lands within a few pixels of
    the true ink extents — no dilation slop."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    page = make_text_page(width=500, height=400, word_len=(40, 90))
    expected = ink_bbox(page)
    box = tool["compute"](page, {"margin_px": 0})["params"]["crop_box"]

    for got, want in zip(box, expected):
        assert abs(got - want) <= 3, f"crop_box {box} vs ink bbox {expected}"


def test_tight_text_crop_ignores_stray_marks():
    """Specks and isolated marks outside the text block must not push the
    box out — that is exactly the 'sometimes leaves margins' failure."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    page = make_text_page(width=500, height=400, word_len=(40, 90))
    expected = ink_bbox(page)

    page[8:11, 480:483] = 20      # dust speck, top-right corner
    page[385:397, 5:17] = 20      # larger stray mark, bottom-left corner,
                                  # clearly outside the text column
    box = tool["compute"](page, {"margin_px": 0})["params"]["crop_box"]

    for got, want in zip(box, expected):
        assert abs(got - want) <= 3, \
            f"stray marks moved the box: {box} vs ink bbox {expected}"


def test_tight_text_crop_keeps_page_number():
    """A page number is small and isolated like a stray mark, but it is real
    content: aligned with the text column, it must stay inside the box so
    margins stay consistent across numbered pages."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    page = make_text_page(width=500, height=400, word_len=(40, 90))
    page[380:390, 240:260] = 20   # "page number": centred, well below the text
    expected = ink_bbox(page)

    box = tool["compute"](page, {"margin_px": 0})["params"]["crop_box"]
    assert abs(box[3] - expected[3]) <= 3, \
        f"page number was cropped away: box {box}, ink bbox {expected}"


def test_tight_text_crop_blank_page_with_show_through():
    """A blank page showing the backside text faintly through the paper is
    blank: crop to the paper, never to the show-through or edge shadows."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    page = np.full((400, 300, 3), 225, dtype=np.uint8)
    for y in range(60, 340, 24):            # faint show-through "text"
        page[y:y + 8, 40:260] = 205
    result = tool["compute"](page, {})

    assert result["params"]["crop_box"] == result["params"]["page_box"]
    assert any("blank" in w.lower() or "no printed content" in w.lower()
               or "no content" in w.lower() for w in result["warnings"]), \
        result["warnings"]
    processed = tool["apply"](page, result)
    assert processed.shape[0] >= 390 and processed.shape[1] >= 290, \
        f"blank page cropped to {processed.shape}"


def test_tight_text_crop_blank_page_ignores_scanner_band():
    """A blank page bordered by the dark scanner bed must crop to the paper,
    not to a sliver of texture inside the dark band."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    page = np.full((400, 300, 3), 225, dtype=np.uint8)
    page[:, :70] = 60                       # scanner-bed band, left edge
    page[150:310, 30:45] = 0                # dark streak inside the band
    result = tool["compute"](page, {})

    box = result["params"]["crop_box"]
    assert box == result["params"]["page_box"]
    assert box[0] >= 60, f"crop {box} still inside the scanner band"
    assert box[2] - box[0] >= 200 and box[3] - box[1] >= 380, \
        f"blank page cropped to a sliver: {box}"


def test_tight_text_crop_cover_is_not_blank():
    """A book cover (light text on dark art) has no dark-ink box, but it is
    not a blank page: the blank fallback must never fire on a dark scan."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    cover = np.full((400, 300, 3), 80, dtype=np.uint8)   # dark background
    cover[100:140, 60:240] = 230                         # light title text
    cover[200:220, 90:210] = 220
    result = tool["compute"](cover, {})

    assert not any("cropped to the paper" in w for w in result["warnings"]), \
        result["warnings"]


def test_tight_text_crop_keeps_sparse_dark_content():
    """A near-blank page with one real (dark) line of text is NOT blank:
    the box must hug that line, not fall back to the paper."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    page = np.full((400, 300, 3), 225, dtype=np.uint8)
    for x0 in (80, 150, 220):               # three word blocks, one line
        page[180:188, x0:x0 + 20] = 20
    result = tool["compute"](page, {"margin_px": 0})

    box = result["params"]["crop_box"]
    expected = [80, 180, 240, 188]
    for got, want in zip(box, expected):
        assert abs(got - want) <= 3, f"crop_box {box} vs line bounds {expected}"
    assert not any("blank" in w.lower() for w in result["warnings"]), \
        result["warnings"]


def test_tight_text_crop_ignores_hand_in_frame():
    """A hand holding the page reaches past the border band and its crease
    shadows can be as dark as ink — but every piece sits beside the text
    column, so none may widen the box. Marks over the text region
    (highlighter) must still be kept."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    canvas = np.full((400, 700, 3), 235, dtype=np.uint8)
    canvas[:, 200:700] = make_text_page(width=500, height=400,
                                        word_len=(40, 90))
    expected = ink_bbox(canvas)

    canvas[120:260, 100:130] = (200, 150, 125)   # flesh, past the band
    canvas[160:200, 132:140] = (90, 50, 40)      # dark crease shadow
    box = tool["compute"](canvas, {"margin_px": 0})["params"]["crop_box"]
    for got, want in zip(box, expected):
        assert abs(got - want) <= 3, \
            f"hand in frame moved the box: {box} vs ink bbox {expected}"

    # Marks overlapping the text column are content (e.g. highlighter)
    page2 = make_text_page(width=500, height=400, word_len=(40, 90))
    page2[200:212, 100:300] = (250, 240, 120)
    result = tool["compute"](page2, {"margin_px": 0})
    assert not any("beside the text column" in w for w in result["warnings"]), \
        result["warnings"]


def test_tight_text_crop_hand_on_blank_page():
    """A hand holding an otherwise blank page must never become 'the
    content': flesh is border-connected non-paper material, removed at
    pixel level, so the page takes the blank path and crops to the paper
    beside the hand — and apply() paints any flesh remnant out, so no
    skin tone survives into the output."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    page = np.full((400, 300, 3), 225, dtype=np.uint8)
    page[:, :30] = 10                            # scanner bed, left edge
    page[150:320, :80] = (200, 150, 125)         # hand entering from the left
    page[200:280, 60:70] = (60, 30, 25)          # dark crease shadow
    result = tool["compute"](page, {})

    box = result["params"]["crop_box"]
    assert box == result["params"]["page_box"], result["warnings"]
    assert box[0] >= 40, f"crop {box} still includes the hand"
    assert box[2] - box[0] >= 180, f"blank page cropped to a sliver: {box}"

    out = tool["apply"](page, result)
    rb = out[..., 0].astype(np.int16) - out[..., 2].astype(np.int16)
    assert int(rb.max()) < 50, "flesh survived into the cropped output"


def test_tight_text_crop_design_page_guard():
    """A cover's dark design band touching the clipped scan edge is
    border-connected exactly like a hand — but removing it would strip a
    large share of the ink while leaving strong dark print, so the
    design-page guard must keep its hands off: the title around the band
    stays in the box, and the band is not painted over in the output."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", "tight_text_crop")
    cover = np.full((400, 300, 3), 225, dtype=np.uint8)
    for y0 in (*range(90, 170, 20), *range(260, 300, 20)):   # title blocks
        for x0 in range(60, 240, 30):
            cover[y0:y0 + 10, x0:x0 + 22] = 20
    cover[200:246, :] = (60, 40, 30)             # full-width dark design band
    cover[380:, :] = 10                          # scanner bed below the cover
    result = tool["compute"](cover, {})

    box = result["params"]["crop_box"]
    assert box[1] <= 92 and box[3] >= 288, \
        f"title around the band was cropped away: {box}"
    out = tool["apply"](cover, result)
    band_row = out[220 - box[1]]
    assert int(band_row.mean()) < 120, "design band was painted over"


NEW_TOOLS = ["edge_profile_crop", "text_region_crop", "page_quad_crop",
             "tight_text_crop"]


@pytest.mark.parametrize("tool_name", NEW_TOOLS)
def test_blank_page_is_not_cropped(tool_name):
    """A featureless page must come through unchanged, not phantom-cropped."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", tool_name)
    blank = np.full((200, 150, 3), 245, dtype=np.uint8)
    result = tool["compute"](blank, {})
    processed = tool["apply"](blank, result)
    assert processed.shape[0] >= 190 and processed.shape[1] >= 140, \
        f"{tool_name} cropped a blank page to {processed.shape}"


@pytest.mark.parametrize("tool_name", NEW_TOOLS)
def test_degenerate_manual_box_is_rejected(tool_name):
    """apply() with an inverted/empty manual box returns the image unchanged
    rather than raising or emitting a zero-size array."""
    from pipeline.registry import get_tool

    tool = get_tool("crop", tool_name)
    image = make_scan_with_border()
    result = tool["compute"](image, {})
    param_name = "page_quad" if tool_name == "page_quad_crop" else "crop_box"
    result["params"][param_name] = [50, 50, 50, 50] if param_name == "crop_box" \
        else [50, 50, 50, 50, 50, 50, 50, 50]
    processed = tool["apply"](image, result)
    assert processed.shape == image.shape
