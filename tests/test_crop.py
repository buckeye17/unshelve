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


def make_held_page(paper=(215, 220, 226)) -> tuple[np.ndarray, list[int]]:
    """A 1000x1400 page of letter-sized marks in rows, as (image, body ink
    box). Large enough for the size-relative rules of tight_text_crop."""
    page = np.full((1400, 1000, 3), paper, dtype=np.uint8)
    for y in range(200, 1200, 30):
        for x in range(200, 800, 14):
            if (x // 14) % 7:                    # word gaps
                page[y:y + 14, x:x + 8] = 25
    ys, xs = np.nonzero(page[..., 0] < 128)
    return page, [int(xs.min()), int(ys.min()),
                  int(xs.max()) + 1, int(ys.max()) + 1]


def _tight(page):
    from pipeline.registry import get_tool
    tool = get_tool("crop", "tight_text_crop")
    result = tool["compute"](page, {})
    return result, tool["apply"](page, result)


def _assert_box(box, expected, why):
    assert max(abs(a - b) for a, b in zip(box, expected)) <= 4, \
        f"{why}: {box} vs {expected}"


def test_tight_text_crop_keeps_text_on_tinted_paper():
    """A pinkish cast along the bottom of the page is warmer than the paper
    and connected to the scan edge like a hand, but it is paper: the lines
    printed on it must stay in the box and must not be painted out."""
    page, expected = make_held_page()
    tint = np.zeros_like(page, dtype=np.int16)
    tint[1100:] = (18, -8, -20)                  # ~38 warmer, a little darker
    page = np.clip(page.astype(np.int16) + tint, 0, 255).astype(np.uint8)

    result, out = _tight(page)
    _assert_box(result["params"]["crop_box"], expected, "tinted lines cropped")
    left, top, right, bottom = result["params"]["crop_box"]
    assert np.array_equal(out, page[top:bottom, left:right]), \
        "text on tinted paper was painted over"


def test_tight_text_crop_keeps_region_that_carries_print():
    """However warm it is, a border region with rows of letters on it is not
    a hand (a cover's title band): keep it, and flag the page."""
    page, _ = make_held_page()
    band = page[1000:1400]
    band[band[..., 0] > 128] = (205, 165, 125)
    result, out = _tight(page)
    left, top, right, bottom = result["params"]["crop_box"]
    assert bottom >= 1180, f"lines on the band were cropped away: {bottom}"
    assert np.array_equal(out, page[top:bottom, left:right])
    assert result["confidence"] <= 0.4
    assert any("carries about" in w for w in result["warnings"])


@pytest.mark.parametrize("y", [140, 1240])
@pytest.mark.parametrize("x", [130, 850])
def test_tight_text_crop_keeps_page_number_in_outer_margin(x, y):
    """Some books print the page number beside the text column, level with
    the header or footer. It is content, unlike an edge mark at mid-page."""
    page, body = make_held_page()
    for x0 in range(400, 600, 14):               # running head / foot
        if (x0 // 14) % 7:
            page[y:y + 14, x0:x0 + 8] = 25
    for x0 in (x, x + 12):                       # two digits
        page[y:y + 14, x0:x0 + 8] = 25
    expected = [min(x, body[0]), min(y, body[1]),
                max(x + 20, body[2]), max(y + 14, body[3])]
    box = _tight(page)[0]["params"]["crop_box"]
    _assert_box(box, expected, "page number cropped away")

    page[690:704, 90:110] = 25                   # same size, beside the body
    box = _tight(page)[0]["params"]["crop_box"]
    _assert_box(box, expected, "mark beside the body moved the box")


def test_tight_text_crop_keeps_thin_header_near_the_edge():
    """Thin small capitals read lighter than body print, and shading near
    the edge lightens them further; a finger's edge is lighter still."""
    page, body = make_held_page(paper=(225, 228, 232))
    for x0 in range(350, 650, 14):
        if (x0 // 14) % 7:
            page[100:114, x0:x0 + 8] = 85
    box = _tight(page)[0]["params"]["crop_box"]
    _assert_box(box, [body[0], 100, body[2], body[3]], "header cropped away")


def test_tight_text_crop_removes_hand_when_bed_fills_half_the_scan():
    """Bed and hand can cover so much of the scan that it is no longer
    mostly paper-bright. The held page still is, so both must go."""
    page, body = make_held_page()
    scan = np.full((1400, 1900, 3), 6, dtype=np.uint8)
    scan[:, 900:] = page
    scan[600:900, 200:1060] = (200, 145, 120)    # hand over the paper edge
    for y in range(620, 890, 20):                # creases, wide as a word
        scan[y:y + 6, 940:1040] = (90, 50, 40)
    result, out = _tight(scan)
    _assert_box(result["params"]["crop_box"],
                [body[0] + 900, body[1], body[2] + 900, body[3]],
                "bed or hand in the crop")
    assert result["confidence"] > 0.9
    rb = out[..., 0].astype(np.int16) - out[..., 2].astype(np.int16)
    assert int(rb.max()) < 30, "hand survived into the output"


def test_tight_text_crop_removes_a_narrow_bed_beside_two_words():
    """Elect in the Son 233: the bed covers about a tenth of the scan, but is
    more than half of all ink, like a cover's design."""
    import cv2
    from pipeline.stages.crop import tight_text_crop as crop
    scan = np.full((1400, 1000, 3), (215, 220, 226), dtype=np.uint8)
    for x in (*range(400, 470, 14), *range(500, 598, 14)):
        scan[300:330, x:x + 8] = 25
    cv2.fillPoly(scan, [np.array([[960, 0], [1000, 0], [1000, 1400],
                                  [780, 1400]], np.int32)], (8, 8, 8))
    gray = cv2.cvtColor(scan, cv2.COLOR_RGB2GRAY)
    _, removed, _ = crop._removal_mask(scan, gray, crop._ink_mask(gray))
    assert removed is not None and removed[gray < 20].mean() > 0.99
    result, _ = _tight(scan)
    _assert_box(result["params"]["crop_box"], [400, 300, 592, 330],
                "bed in the crop")


def test_streaks_along_the_scan_edge_are_not_print():
    """Elect in the Son 32: deskew smears the scan's last row downwards."""
    page, body = make_held_page()
    page[1370:, 100:900] = 90                    # bed below the page
    for x in range(200, 480, 14):
        page[1382:, x:x + 8] = 15
        page[1382:, x + 8:x + 14] = 150
    result, _ = _tight(page)
    _assert_box(result["params"]["crop_box"], body, "text cut")
    assert result["confidence"] > 0.9


def _held_scan(page: np.ndarray, hand_rows=(600, 900)) -> np.ndarray:
    """*page* at the right of a scan otherwise filled by bed and a hand."""
    scan = np.full((1400, 2000, 3), 6, dtype=np.uint8)
    scan[:, 1000:] = page
    top, bottom = hand_rows
    scan[top:bottom, 200:1100] = (230, 180, 160)
    for y in range(top + 20, bottom - 10, 20):
        scan[y:y + 6, 300:1040] = (90, 50, 40)
    return scan


def test_tight_text_crop_blank_page_held_off_centre():
    """The scan's centre is not on the page here; the paper still is what a
    blank page must be cropped to."""
    result, _ = _tight(_held_scan(
        np.full((1400, 1000, 3), (215, 220, 226), dtype=np.uint8)))
    left, top, right, bottom = result["params"]["crop_box"]
    assert left >= 990 and right == 2000 and bottom - top == 1400


@pytest.mark.parametrize("hand_rows", [(600, 900), (500, 1050)])
def test_tight_text_crop_sparse_page_held_by_a_hand(hand_rows):
    """On a page with little print the hand is a large share of the ink,
    like a cover's design. The scanner bed around it says it is a hand, also
    when the hand is so large and bright that the scan passes for paper."""
    page = np.full((1400, 1000, 3), (215, 220, 226), dtype=np.uint8)
    for y in range(200, 440, 30):
        for x in range(200, 800, 14):
            if (x // 14) % 7:
                page[y:y + 14, x:x + 8] = 25
    scan = _held_scan(page, hand_rows)
    result, _ = _tight(scan)
    left = result["params"]["crop_box"][0]
    assert left >= 1195, f"hand is still in the crop: {left}"


def test_tight_text_crop_removes_a_fingertip_off_the_border():
    """Bleached at its tip or cut off by deskewing, it does not touch the
    scan border."""
    page, body = make_held_page((255, 255, 255))
    for x in range(214, 980, 14):       # running head, wider than the text
        page[150:164, x:x + 8] = 25
    page[700:780, 930:985] = (235, 150, 70)
    result, out = _tight(page)
    box = result["params"]["crop_box"]
    assert box[1] <= 154 and box[2] >= 970, "running head cut"
    warm = out[..., 0].astype(int) - out[..., 2]
    assert warm.max() < 20


def test_tight_text_crop_keeps_highlighting():
    page, body = make_held_page((255, 255, 255))
    ink = page[..., 0] < 128
    mark = np.zeros(ink.shape, bool)
    mark[500:514, 214:330] = True
    page[mark & ~ink] = (255, 240, 60)
    result, out = _tight(page)
    _assert_box(result["params"]["crop_box"], body, "text cut")
    assert (out.astype(int)[..., 0] - out[..., 2] > 100).sum() > 500


@pytest.mark.parametrize("lean", [0, 60])
@pytest.mark.parametrize("hand_on_left", [False, True])
def test_tight_text_crop_drops_a_drawn_hand_beyond_the_page_edge(
        lean, hand_on_left):
    """In a harsh black-and-white scan a hand is only an outline on white."""
    import cv2
    page, body = make_held_page((255, 255, 255))
    scan = np.full((1400, 2000, 3), 255, dtype=np.uint8)
    scan[:, :1000] = page
    cv2.line(scan, (1000 + lean // 2, 0), (1000 - lean // 2, 1399),
             (20, 20, 20), 8)
    cv2.ellipse(scan, (1900, 700), (350, 260), 0, 90, 270, (30, 30, 30), 6)
    cv2.line(scan, (1650, 650), (1800, 720), (30, 30, 30), 6)
    if hand_on_left:
        scan = scan[:, ::-1].copy()
        body = [2000 - body[2], body[1], 2000 - body[0], body[3]]
    result, _ = _tight(scan)
    _assert_box(result["params"]["crop_box"], body, "hand kept or text cut")


def test_tight_text_crop_keeps_both_pages_of_a_spread():
    import cv2
    page, body = make_held_page((255, 255, 255))
    scan = np.hstack([page, page])
    cv2.line(scan, (1000, 0), (1000, 1399), (20, 20, 20), 8)
    result, _ = _tight(scan)
    left, _, right, _ = result["params"]["crop_box"]
    assert left <= body[0] + 4 and right >= 1000 + body[2] - 4


def test_a_line_on_a_shown_through_page_is_not_blank():
    """The end of a chapter: little small print over strong show-through was
    taken for a blank page and erased."""
    from tests.test_blank_pages import _as_rgb, _paper, _show_through
    page = _as_rgb(_show_through(_paper(1400, 1000)))
    for x in range(200, 800, 14):
        if (x // 14) % 7:
            page[200:210, x:x + 5] = 25
    result, _ = _tight(page)
    assert not result["params"].get("blank"), result["warnings"]
    _assert_box(result["params"]["crop_box"], [214, 200, 779, 210], "not the print")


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


# ── Whole letters at the crop's edge ──────────────────────────────────────────

def _digits(page: np.ndarray, x: int, y: int, count: int, ink=25) -> None:
    """*count* letter-sized marks from (x, y) on, spaced like a number."""
    for k in range(count):
        page[y:y + 14, x + 12 * k:x + 12 * k + 8] = ink


def test_tight_text_crop_keeps_the_soft_edge_of_letters():
    """The last pixels of a blurred letter are lighter than ink. They belong
    to it, and cutting them leaves a straight edge."""
    page, body = make_held_page()
    left, right = body[0], body[2]
    for y in range(200, 1200, 30):
        for x, grey in ((left - 5, 150), (left - 2, 110),
                        (right, 110), (right + 2, 150)):
            page[y:y + 14, x:x + 3] = np.minimum(page[y:y + 14, x:x + 3], grey)
    result, _ = _tight(page)
    box = result["params"]["crop_box"]
    assert left - 8 <= box[0] <= left - 5, box
    assert right + 5 <= box[2] <= right + 8, box
    assert result["params"]["cut_ink"] == 0


def test_tight_text_crop_keeps_the_dots_above_the_first_line():
    """Middle Knowledge xviii: the dots were too small to count as content."""
    page, body = make_held_page()
    for x in (300, 370, 440):
        page[195:198, x:x + 3] = 25
    box = _tight(page)[0]["params"]["crop_box"]
    assert body[1] - 10 <= box[1] <= 195, box


def test_tight_text_crop_dust_beside_the_text_does_not_move_it():
    page, body = make_held_page()
    page[500:504, 182:186] = 25
    page[700:704, body[2] - 2:body[2] + 4] = 25
    _assert_box(_tight(page)[0]["params"]["crop_box"], body, "dust in the box")


def test_tight_text_crop_takes_in_a_number_that_it_would_cut():
    """Problem of Evil, contents: one line ends in a number that stands apart
    from it, and the box ran through the number."""
    page, body = make_held_page()
    _digits(page, body[2] + 28, 680, 3)             # beside the text
    page[230:244, body[2] - 8:body[2] + 36] = 25    # a line that is longer
    result, _ = _tight(page)
    assert result["params"]["crop_box"][2] >= body[2] + 28 + 32
    assert result["params"]["cut_ink"] == 0


def test_tight_text_crop_keeps_a_whole_rule_but_not_a_stickers_edge():
    page, body = make_held_page()
    _digits(page, 450, 140, 8)
    page[170:173, 214:880] = 40                     # below a running header
    result, _ = _tight(page)
    assert result["params"]["crop_box"][2] >= 880
    # The text is centred without it
    assert abs(result["params"]["column_x"][1] - body[2]) <= 4

    page, body = make_held_page()
    page[221:224, 650:900] = 40
    assert _tight(page)[0]["params"]["crop_box"][2] <= body[2] + 4


def test_ink_on_the_crop_edge_sends_the_page_to_review():
    """What the crop cannot take in whole is reported, so that somebody looks
    at it: here a stroke that goes on far beyond the text."""
    import cv2
    from pipeline.book.review import all_reasons
    from pipeline.stages.crop import tight_text_crop as crop
    page, body = make_held_page()
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    text = gray < 128
    assert crop._whole_letters(gray, None, text, body, 14)[1] == 0
    gray[600:620, body[2] - 20:body[2] + 120] = 25
    box, cut = crop._whole_letters(gray, None, text, body, 14)
    assert box == body and cut == 20

    def reasons(cut, **crop_entry):
        return all_reasons({"transforms": {"crop": {
            "params": {"cut_ink": cut}, "confidence": 0.95, **crop_entry}}})
    assert reasons(20) == ["ink on the crop edge"]
    assert reasons(2) == [] and reasons(None) == []
    assert reasons(20, manual_override=True) == []


def test_grey_print_on_the_crop_edge_is_reported():
    """Excusing Sinners 27: a part title in grey lies across the crop's edge
    in pieces too faint for ink."""
    import cv2
    from pipeline.stages.crop import tight_text_crop as crop
    page, body = make_held_page()
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    text = gray < 128
    for x in range(300, 440, 28):
        gray[180:206, x + 9:x + 13] = 160
    assert crop._whole_letters(gray, None, text, body, 14)[1] >= 3


# ── Columns of numbers ────────────────────────────────────────────────────────

def _join_lines(page: np.ndarray, rows, left: int, right: int) -> None:
    """Close the gaps between the words, so that a line is one piece."""
    for y in rows:
        page[y + 5:y + 9, left:right] = 25


def make_contents_page(chapter_numbers: bool = False) -> np.ndarray:
    """Lines of text with page numbers in a column of their own; the first
    and last number are narrower than the others."""
    page = np.full((1400, 1000, 3), (215, 220, 226), dtype=np.uint8)
    rows = range(200, 1000, 80)
    for k, y in enumerate(rows):
        for x in range(200, 640, 14):
            page[y:y + 14, x:x + 8] = 25
        digits = 1 if y in (rows[0], rows[-1]) else 2 + k % 2
        _digits(page, 800 - 12 * digits, y, digits)
        if chapter_numbers and k % 2:
            _digits(page, 140, y, 1)
    page[rows[4]:rows[4] + 14, 800:806] = 25        # one is set wider
    _join_lines(page, rows, 200, 640)
    return page


@pytest.mark.parametrize("chapter_numbers", [False, True])
def test_tight_text_crop_keeps_columns_of_numbers(chapter_numbers):
    """Elect in the Son 11, God's Greater Glory 9: the numbers of a contents
    page were taken for a hand beside the text. They are text, for the crop
    and for centring the page."""
    result, _ = _tight(make_contents_page(chapter_numbers))
    params = result["params"]
    _assert_box(params["crop_box"], [140 if chapter_numbers else 200,
                                     200, 806, 934], "numbers cut")
    assert params["cut_ink"] == 0
    assert params["column_x"] == [params["crop_box"][0],
                                  params["crop_box"][2]]


def test_notes_in_the_margin_are_no_column_of_numbers():
    page, body = make_held_page()
    _join_lines(page, range(200, 1200, 30), body[0], body[2])
    for y in (290, 320, 350, 380):
        _digits(page, 860, y, 8 if y != 380 else 3)
    column = _tight(page)[0]["params"]["column_x"]
    assert abs(column[0] - body[0]) <= 4 and abs(column[1] - body[2]) <= 4


def _opening(ink: int, blur: int = 0, warm: int = 0) -> np.ndarray:
    """A page of text whose chapter number, a large 7, stands above it."""
    import cv2
    page = np.full((1600, 1100, 3), 230, np.uint8)
    for y in range(500, 1400, 40):
        _digits(page, 150, y, 40)
        page[y:y + 18, 150:950] = np.minimum(
            page[y:y + 18, 150:950], 60)[:, :]
        page[y:y + 18, 150:950:20] = 230
    number = np.full((160, 160), 230, np.uint8)
    number[30:66, 30:130] = ink
    cv2.fillPoly(number, [np.array([[84, 66], [130, 66], [86, 130],
                                    [40, 130]], np.int32)], ink)
    if blur:
        number = cv2.GaussianBlur(number, (0, 0), blur)
    colour = np.dstack([number, number, number.astype(int) - (
        warm * (number < 225))]).clip(0, 255).astype(np.uint8)
    page[340:500, 780:940] = colour
    return page


def test_tight_text_crop_keeps_a_large_grey_chapter_number():
    """Only scraps of it are darker than their surroundings."""
    from pipeline.stages.crop import tight_text_crop
    for ink in (150, 185, 200):
        box = tight_text_crop.compute(_opening(ink), {})["params"]["crop_box"]
        assert 360 <= box[1] <= 372, (ink, box)


def test_tight_text_crop_leaves_out_what_shows_through():
    """The other side's heading is as grey, but soft; a stain has a colour."""
    from pipeline.stages.crop import tight_text_crop
    for page in (_opening(195, blur=3), _opening(195, warm=60)):
        box = tight_text_crop.compute(page, {})["params"]["crop_box"]
        assert box[1] >= 490, box


def _two(page: np.ndarray, x: int, y: int) -> None:
    """A small 2 that has come apart into its bow and its foot."""
    page[y:y + 9, x + 3:x + 21] = 25
    page[y + 16:y + 25, x:x + 24] = 25


def _text_with_header() -> np.ndarray:
    page = np.full((1600, 1100, 3), 230, np.uint8)
    for y in range(140, 1400, 70):
        page[y:y + 34, 200:950] = 40
        page[y:y + 34, 200:950:20] = 230
    return page


def test_tight_text_crop_puts_a_broken_page_number_together():
    """Beside the header, where a page number stands. Two specks beside the
    text are dirt along the edge of the paper."""
    from pipeline.stages.crop import tight_text_crop
    plain = _text_with_header()
    left = tight_text_crop.compute(plain, {})["params"]["crop_box"][0]
    assert left >= 195
    number = plain.copy()
    _two(number, 130, 144)
    assert tight_text_crop.compute(number, {})["params"]["crop_box"][0] <= 132
    dirt = plain.copy()
    _two(dirt, 130, 700)
    assert tight_text_crop.compute(dirt, {})["params"]["crop_box"][0] == left
