"""Tests for the page strip's review filter."""
from __future__ import annotations

from callbacks.page_strip_callbacks import _needs_review, cb_render_page_strip


def _page(index, **kw):
    return {"index": index, "filename": f"p{index}.png",
            "transforms": {"crop": {"params": {}}}, **kw}


PAGES = [
    _page(0),                                                  # fine
    _page(1, detected_blank=True),                             # blank to review
    _page(2, page_number={"number": 7, "status": "suspect"}),  # suspect number
    _page(3, detected_blank=True, is_blank=True),              # accepted: done
]


def test_needs_review_predicate():
    assert [_needs_review(p) for p in PAGES] == [False, True, True, False]


def _render(strip_filter):
    cards, _ = cb_render_page_strip(
        {"input_dir": "/nowhere", "pages": PAGES}, {}, {}, False,
        strip_filter, [])
    return cards


def test_strip_unfiltered_shows_every_page():
    assert [c.id["index"] for c in _render("all")] == [0, 1, 2, 3]


def test_strip_review_filter_keeps_only_review_pages():
    assert [c.id["index"] for c in _render("review")] == [1, 2]


def test_strip_review_filter_empty_message():
    clean = [_page(0), _page(1)]
    cards, _ = cb_render_page_strip(
        {"input_dir": "/nowhere", "pages": clean}, {}, {}, False,
        "review", [])
    assert len(cards) == 1
    assert "No pages need review" in cards[0].children
