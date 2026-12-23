"""Tests for the page strip's review filter."""
from __future__ import annotations

from callbacks.page_strip_callbacks import _review_reasons, cb_render_page_strip


def _page(index, **kw):
    return {"index": index, "filename": f"p{index}.png",
            "transforms": {"crop": {"params": {}}}, **kw}


def _pn(status, number=7):
    return {"number": number, "kind": "arabic", "status": status}


PAGES = [
    _page(0, detected_blank=False, blank_confidence=0.95,
          page_number=_pn("verified")),                        # fine
    _page(1, detected_blank=True, blank_confidence=0.9),       # blank to review
    _page(2, page_number=_pn("suspect")),                      # sequence breaks
    _page(3, detected_blank=True, is_blank=True,
          page_number=_pn("inferred", 4)),                     # accepted: done
    _page(4, detected_blank=False, blank_confidence=0.6),      # uncertain blank
    _page(5, page_number=_pn("unknown", None)),                # order unconfirmed
]


def test_review_reasons():
    assert [_review_reasons(p) for p in PAGES] == [
        [], ["possible blank"], ["breaks page order"], [],
        ["uncertain blank"], ["order unconfirmed"]]


def test_confirmed_order_is_not_flagged():
    # verified and inferred both prove the page's position
    assert _review_reasons(_page(0, page_number=_pn("verified"))) == []
    assert _review_reasons(_page(0, page_number=_pn("inferred"))) == []


def test_doubtful_crop_is_flagged_until_set_by_hand():
    def page(**crop):
        return _page(0, transforms={"crop": {"params": {}, **crop}})
    assert _review_reasons(page(confidence=0.4)) == ["check crop"]
    assert _review_reasons(page(confidence=0.99)) == []
    assert _review_reasons(page(confidence=None, manual_override=True)) == []


def test_review_reasons_combine():
    page = _page(0, detected_blank=True, page_number=_pn("suspect"))
    assert _review_reasons(page) == ["possible blank", "breaks page order"]


def test_unanalysed_page_has_no_reason():
    # Neither book pass has run: no blank verdict, no page-number entry
    assert _review_reasons(_page(0)) == []


def _render(strip_filter):
    cards, _ = cb_render_page_strip(
        {"input_dir": "/nowhere", "pages": PAGES}, {}, {}, False,
        strip_filter, [])
    return cards


def test_strip_unfiltered_shows_every_page():
    assert [c.id["index"] for c in _render("all")] == [0, 1, 2, 3, 4, 5]


def test_strip_review_filter_keeps_only_review_pages():
    assert [c.id["index"] for c in _render("review")] == [1, 2, 4, 5]


def test_review_cards_state_their_reason():
    def reason_line(card):
        texts = [ch.children for ch in card.children
                 if getattr(ch, "className", "") == "page-card-review"]
        return texts[0] if texts else None
    by_index = {c.id["index"]: reason_line(c) for c in _render("all")}
    assert by_index[0] is None
    assert by_index[1] == "possible blank"
    assert by_index[2] == "breaks page order"
    assert by_index[3] is None            # accepted blank, order inferred
    assert by_index[4] == "uncertain blank"
    assert by_index[5] == "order unconfirmed"


def test_strip_review_filter_empty_message():
    clean = [_page(0), _page(1)]
    cards, _ = cb_render_page_strip(
        {"input_dir": "/nowhere", "pages": clean}, {}, {}, False,
        "review", [])
    assert len(cards) == 1
    assert "No pages need review" in cards[0].children
