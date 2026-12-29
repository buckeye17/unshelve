"""Why a page is in Review."""
from __future__ import annotations

from pipeline.book.review import review_reasons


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
    assert [review_reasons(p) for p in PAGES] == [
        [], ["possible blank"], ["breaks page order"], [],
        ["uncertain blank"], ["order unconfirmed"]]


def test_confirmed_order_is_not_flagged():
    # verified and inferred both prove the page's position
    assert review_reasons(_page(0, page_number=_pn("verified"))) == []
    assert review_reasons(_page(0, page_number=_pn("inferred"))) == []


def test_doubtful_crop_is_flagged_until_set_by_hand():
    def page(**crop):
        return _page(0, transforms={"crop": {"params": {}, **crop}})
    assert review_reasons(page(confidence=0.4)) == ["check crop"]
    assert review_reasons(page(confidence=0.99)) == []
    assert review_reasons(page(confidence=None, manual_override=True)) == []


def test_review_reasons_combine():
    page = _page(0, detected_blank=True, page_number=_pn("suspect"))
    assert review_reasons(page) == ["possible blank", "breaks page order"]


def test_unanalysed_page_has_no_reason():
    # Neither book pass has run: no blank verdict, no page-number entry
    assert review_reasons(_page(0)) == []


def test_page_left_out_of_processing_is_flagged():
    from pipeline.book.review import all_reasons, book_facts
    nothing = {"crop": None, "scale": None}      # as the project store has it
    pages = [_page(0), _page(1), _page(2, transforms=nothing)]
    facts = book_facts(pages)
    assert [all_reasons(p, facts) for p in pages] == [[], [], ["not processed"]]
    # A book that was never processed has nothing to flag
    pages = [_page(i, transforms=nothing) for i in range(3)]
    assert all_reasons(pages[0], book_facts(pages)) == []


def test_failed_step_is_flagged():
    from store.project import store_transforms
    page = _page(0, transforms=store_transforms({
        "crop": {"tool_name": "a", "warnings": ["ERROR: broken\nTraceback"]},
        "scale": {"tool_name": "b", "warnings": ["x"]}}))
    assert review_reasons(page) == ["crop failed"]


# ── Size, duplicates, reviewed pages, navigation ──────────────────────────────

def _sized(index, w=2267, h=3508, **kw):
    crop = kw.pop("crop", {})
    return _page(index, transforms={
        "crop": {"params": {}, **crop},
        "scale": {"params": {"target_width_px": w, "target_height_px": h}},
    }, **kw)


def test_off_size_page_is_flagged_unless_deliberate():
    from pipeline.book.review import book_facts
    pages = [_sized(i) for i in range(8)]
    pages[2] = _sized(2, w=2480, h=2900)
    pages[3] = _sized(3, w=2480, h=2900, crop={"manual_override": True})
    pages[4] = _sized(4, w=2480, h=2900, crop={"params": {"cover": True}})
    pages[5] = _sized(5, w=2300)            # within the tolerance
    facts = book_facts(pages)
    assert [i for i, p in enumerate(pages) if review_reasons(p, facts)] == [2]
    assert review_reasons(pages[2], facts) == ["unusual size"]
    # Too few pages to know the usual size
    assert review_reasons(pages[2], book_facts(pages[:4])) == []


def test_duplicate_scan_names_the_other_copy():
    from pipeline.book.review import book_facts
    pages = [_page(10), _page(11, page_number={**_pn("suspect"),
                                               "duplicate_of": 12}),
             _page(12, page_number={**_pn("verified"), "duplicate_of": 11})]
    facts = book_facts(pages)
    assert review_reasons(pages[1], facts) == ["duplicate scan (p.3)"]
    assert review_reasons(pages[2], facts) == ["duplicate scan (p.2)"]


def test_reviewed_page_returns_for_a_new_reason():
    page = _page(0, page_number=_pn("unknown"), reviewed=["order unconfirmed"])
    assert review_reasons(page) == []
    page["detected_blank"] = True
    assert review_reasons(page) == ["possible blank"]
