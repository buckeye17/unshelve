"""Tests for the page strip's review filter."""
from __future__ import annotations

from callbacks.page_strip_callbacks import _review_reasons, cb_render_page_strip


def _page(index, **kw):
    return {"index": index, "filename": f"p{index}.png",
            "transforms": {"crop": {"params": {}}}, **kw}


PAGES = [
    _page(0, detected_blank=False, blank_confidence=0.95),        # fine
    _page(1, detected_blank=True, blank_confidence=0.9),          # blank to review
    _page(2, page_number={"number": 7, "status": "suspect"}),     # suspect number
    _page(3, detected_blank=True, is_blank=True),                 # accepted: done
    _page(4, detected_blank=False, blank_confidence=0.6),         # uncertain blank
]


def test_review_reasons():
    assert [_review_reasons(p) for p in PAGES] == [
        [], ["possible blank"], ["suspect page №"], [], ["uncertain blank"]]


def test_review_reasons_combine():
    page = _page(0, detected_blank=True,
                 page_number={"number": 3, "status": "suspect"})
    assert _review_reasons(page) == ["possible blank", "suspect page №"]


def test_unanalysed_page_has_no_blank_reason():
    # detected_blank None (book pass not run yet) must not flag the page
    assert _review_reasons(_page(0)) == []


def _render(strip_filter):
    cards, _ = cb_render_page_strip(
        {"input_dir": "/nowhere", "pages": PAGES}, {}, {}, False,
        strip_filter, [])
    return cards


def test_strip_unfiltered_shows_every_page():
    assert [c.id["index"] for c in _render("all")] == [0, 1, 2, 3, 4]


def test_strip_review_filter_keeps_only_review_pages():
    assert [c.id["index"] for c in _render("review")] == [1, 2, 4]


def test_review_cards_state_their_reason():
    def reason_line(card):
        texts = [ch.children for ch in card.children
                 if getattr(ch, "className", "") == "page-card-review"]
        return texts[0] if texts else None
    by_index = {c.id["index"]: reason_line(c) for c in _render("all")}
    assert by_index[0] is None
    assert by_index[1] == "possible blank"
    assert by_index[2] == "suspect page №"
    assert by_index[3] is None            # accepted blank: nothing to review
    assert by_index[4] == "uncertain blank"


def test_strip_review_filter_empty_message():
    clean = [_page(0), _page(1)]
    cards, _ = cb_render_page_strip(
        {"input_dir": "/nowhere", "pages": clean}, {}, {}, False,
        "review", [])
    assert len(cards) == 1
    assert "No pages need review" in cards[0].children
