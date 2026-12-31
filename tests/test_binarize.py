"""Auto-binarize: applied to largely black-and-white pages, skipped for
colour or photographic content, manual override respected."""
from __future__ import annotations

import numpy as np

from tests.test_cv_orientation import make_text_page


def _tool():
    from pipeline.registry import get_tool
    return get_tool("binarize", "auto_binarize")


def test_registered_with_schemas():
    tool = _tool()
    assert tool["display_name"] == "Auto Binarize"
    assert [s["name"] for s in tool["result_schema"]] == ["apply_binarization"]


def test_text_page_is_binarized():
    tool = _tool()
    page = make_text_page(width=500, height=400, word_len=(40, 90))
    result = tool["compute"](page, {})
    assert result["params"]["apply_binarization"] == 1

    out = tool["apply"](page, result)
    assert set(np.unique(out)) <= {0, 255}
    assert (out == 0).any() and (out == 255).any()   # ink and paper survive


def test_photograph_page_is_passed_through():
    tool = _tool()
    rng = np.random.default_rng(7)
    photo = rng.integers(40, 215, size=(400, 300), dtype=np.uint8)
    photo = np.stack([photo] * 3, axis=-1)            # grey photo: no colour,
    result = tool["compute"](photo, {})               # but full of midtones
    assert result["params"]["apply_binarization"] == 0
    assert any("skipped" in w for w in result["warnings"])
    assert tool["apply"](photo, result) is photo


def test_colour_page_is_passed_through():
    tool = _tool()
    cover = np.zeros((400, 300, 3), dtype=np.uint8)
    cover[:] = (40, 80, 180)                          # saturated blue cover
    cover[150:250, 60:240] = (235, 235, 235)          # light title block
    result = tool["compute"](cover, {})
    assert result["params"]["apply_binarization"] == 0
    assert any("Colour" in w for w in result["warnings"])


def test_blank_page_binarizes_to_white():
    tool = _tool()
    blank = np.full((300, 200, 3), 228, dtype=np.uint8)
    result = tool["compute"](blank, {})
    assert result["params"]["apply_binarization"] == 1
    out = tool["apply"](blank, result)
    assert (out == 255).all()


def _highlighted_page():
    """Text page with a yellow-highlighter band over some text rows
    (marker colour measured on real scans: RGB ≈ (215, 237, 159))."""
    page = make_text_page(width=500, height=400, word_len=(40, 90))
    band = page[100:160]
    paper = (band > 128).all(axis=2)          # highlight tints paper, not ink
    band[paper] = (215, 237, 159)
    return page


def test_highlighted_page_binarizes_and_keeps_highlight():
    tool = _tool()
    page = _highlighted_page()
    result = tool["compute"](page, {})
    assert result["params"]["apply_binarization"] == 1
    assert any("highlighting preserved" in w.lower() for w in result["warnings"])

    out = tool["apply"](page, result)
    from pipeline.stages.binarize.auto_binarize import _HIGHLIGHT_RGB
    band = out[100:160]
    assert ((band == _HIGHLIGHT_RGB).all(axis=2)).mean() > 0.3  # yellow kept
    assert (band == 0).all(axis=2).any()                        # text kept
    outside = np.concatenate([out[:100].reshape(-1, 3),
                              out[160:].reshape(-1, 3)])
    assert set(np.unique(outside)) <= {0, 255}                  # rest is B&W


def test_highlight_preservation_can_be_disabled():
    tool = _tool()
    page = _highlighted_page()
    result = tool["compute"](page, {"preserve_highlights": False})
    # Without preservation the highlight counts as colour: pass through
    assert result["params"]["apply_binarization"] == 0
    assert any("Colour" in w for w in result["warnings"])
    assert tool["apply"](page, result) is page


def test_manual_override_disables_binarization():
    tool = _tool()
    page = make_text_page(width=400, height=300, word_len=(40, 90))
    result = dict(tool["compute"](page, {}))
    result["params"] = {**result["params"], "apply_binarization": 0}
    assert tool["apply"](page, result) is page


def _printed(level, box=None, width=700, height=500, paper=215):
    """Black text with a large letter O of the grey *level* above it, whose
    outline is a little darker, as in a sharpened scan. With *box*, a box of
    that grey with black text on it instead."""
    import cv2
    page = np.full((height, width, 3), paper, dtype=np.uint8)
    text = make_text_page(width=width, height=height - 220, word_len=(40, 90))
    page[220:] = np.minimum(page[220:], text)
    if box:
        page[60:60 + box, 100:600] = (level,) * 3
        cv2.putText(page, "Black on grey", (130, 60 + box // 2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 4)
    else:
        cv2.ellipse(page, (350, 110), (55, 70), 0, 0, 360, (level,) * 3, 50)
        ring = (page[..., 0] == level).astype(np.uint8)
        edge = (ring > 0) & (cv2.erode(ring, np.ones((7, 7), np.uint8)) == 0)
        page[edge] = level - 25
    return cv2.GaussianBlur(page, (3, 3), 0)


def _with_and_without(page, **settings):
    tool = _tool()
    result = tool["compute"](page, settings)
    assert result["params"]["apply_binarization"] == 1
    without = {**result, "params": {**result["params"], "fill_letters": False}}
    return (tool["apply"](page, r)[..., 0] == 0 for r in (result, without))


def test_large_letters_come_out_filled():
    for level in (165, 60):                           # light grey, and black
        page = _printed(level)
        filled, hollow = _with_and_without(page)
        stroke = np.s_[105:115, 285:305]              # inside, on its left
        assert filled[stroke].all()
        assert not hollow[stroke].all()
        assert not filled[90:130, 340:360].any()      # the letter stays open
        assert (filled[230:] == hollow[230:]).all()   # the text is untouched


def test_text_on_a_grey_box_is_not_buried():
    for high in (50, 120):
        page = _printed(150, box=high)
        filled, without = _with_and_without(page, midtone_limit_pct=40)
        assert (filled == without).all()


def test_shadow_and_show_through_are_not_filled():
    import cv2
    page = _printed(60)
    page[:200] = 215
    cv2.ellipse(page, (350, 100), (55, 60), 0, 0, 360, (170,) * 3, 34)
    page[:200] = cv2.GaussianBlur(page[:200], (0, 0), 9)
    filled, without = _with_and_without(page)
    assert (filled == without).all()


def test_a_smudge_is_not_filled():
    """Seen on the back cover of The Book of Why: a grey smear that is sharp
    on one side and fades out on the other."""
    page = _printed(60)
    page[:200] = 215
    down, across = np.mgrid[0:200, 0:700]
    out = np.hypot(down - 100, across - 350) - 30     # from its edge
    fades = np.where(across < 350, 3, 30)
    page[:200] = (165 + 50 * np.clip(out / fades, 0, 1))[..., None]
    page[:200][(abs(out) < 4) & (across < 350)] = 148
    filled, without = _with_and_without(page)
    assert without[60:140, 310:390].any()             # its sharp side is left
    assert (filled == without).all()


def _engraving(page, top, left, high, wide):
    """Draws a small engraving in a frame, as on the title page of Arminian
    Theology: figures close together before a dark ground, each dark grey with
    a darker outline, and light gaps between them."""
    import cv2
    rng = np.random.default_rng(3)
    part = page[top:top + high, left:left + wide]
    part[:] = 95
    for y in range(30, high - 20, 40):
        for x in range(30 + y % 80 // 2, wide - 20, 48):
            at = (x + int(rng.integers(-5, 6)), y + int(rng.integers(-5, 6)))
            size = (int(rng.integers(7, 13)), int(rng.integers(7, 13)))
            turn = int(rng.integers(0, 180))
            cv2.ellipse(part, at, (size[0] + 4, size[1] + 4), turn, 0, 360,
                        (55,) * 3, -1)
            cv2.ellipse(part, at, size, turn, 0, 360, (215,) * 3, -1)
    cv2.rectangle(part, (0, 0), (wide - 1, high - 1), (40,) * 3, 5)
    part[:] = cv2.GaussianBlur(part, (3, 3), 0)


def test_an_engraving_is_left_alone():
    page = _printed(165, width=1100, height=1100)
    _engraving(page, 300, 250, 500, 420)
    filled, without = _with_and_without(page, midtone_limit_pct=40)
    engraving = np.s_[290:810, 240:680]
    assert (filled[engraving] == without[engraving]).all()
    assert filled[105:115, 285:305].all()             # the letter is filled


def test_touching_letters_are_filled():
    """Many holes in a row are a word, not an engraving."""
    import cv2
    page = _printed(60, width=1900)
    page[:200] = 215
    letters = np.zeros(page.shape[:2], np.uint8)
    for x in range(100, 1800, 100):
        cv2.ellipse(letters, (x, 100), (40, 55), 0, 0, 360, 1, 24)
    edge = (letters > 0) & (cv2.erode(letters, np.ones((7, 7), np.uint8)) == 0)
    page[letters > 0] = 165
    page[edge] = 140
    page[:200] = cv2.GaussianBlur(page[:200], (3, 3), 0)
    filled, hollow = _with_and_without(page)
    inside = cv2.erode(letters, np.ones((9, 9), np.uint8)) > 0
    assert filled[inside].mean() > 0.99 > hollow[inside].mean()


def test_filling_letters_can_be_turned_off():
    page = _printed(165)
    filled, hollow = _with_and_without(page)
    again, _ = _with_and_without(page, fill_letters=False)
    assert (again == hollow).all() and (filled != hollow).any()
