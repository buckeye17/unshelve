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
