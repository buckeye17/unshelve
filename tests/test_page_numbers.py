"""Page-number detection and book-level continuity verification.

Validation is pure arithmetic and covered exhaustively; OCR detection gets
one live EasyOCR test on a synthetic page (slow-ish, local-only suite).
"""
from __future__ import annotations

import numpy as np
import pytest

from pipeline.book.page_numbers import (
    classify_token,
    int_to_roman,
    roman_to_int,
    validate_page_numbers,
)


# ── Numeral parsing ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("token,value", [
    ("i", 1), ("iv", 4), ("ix", 9), ("xii", 12), ("xl", 40), ("xc", 90),
    ("cxxiv", 124), ("IV", 4), ("XVIII", 18),
])
def test_roman_to_int_valid(token, value):
    assert roman_to_int(token) == value


@pytest.mark.parametrize("token", ["", "iiii", "vx", "ill", "lid", "ic", "xm", "abc"])
def test_roman_to_int_rejects_malformed(token):
    assert roman_to_int(token) is None


def test_int_to_roman_roundtrip():
    for n in range(1, 400):
        assert roman_to_int(int_to_roman(n)) == n


@pytest.mark.parametrize("text,expected", [
    ("214", ("arabic", 214)),
    (" 7 ", ("arabic", 7)),
    ("[12]", ("arabic", 12)),
    ("xii.", ("roman", 12)),
    ("12a", None),
    ("A12", None),
    ("12345", None),      # too many digits for a page number
    ("0", None),          # zero is never a printed page number
    ("hello", None),
])
def test_classify_token(text, expected):
    assert classify_token(text) == expected


# ── Continuity validation ──────────────────────────────────────────────────────

def _arabic(*nums):
    """Detections helper: ints become arabic detections, None stays None."""
    return [None if n is None else {"number": n, "kind": "arabic", "confidence": 0.9}
            for n in nums]


def _statuses(detections, positions=None):
    return [r["status"] for r in validate_page_numbers(detections, positions)]


def test_clean_sequence_is_verified():
    assert _statuses(_arabic(10, 11, 12, 13)) == ["verified"] * 4


def test_gap_of_unnumbered_pages_verifies_and_infers():
    """The user's core spec: anchors several pages apart verify when the
    count of unnumbered pages in between is exactly right."""
    res = validate_page_numbers(_arabic(5, None, None, 8, 9))
    assert [r["status"] for r in res] == \
        ["verified", "inferred", "inferred", "verified", "verified"]
    assert [r["number"] for r in res] == [5, 6, 7, 8, 9]


def test_wrong_gap_length_is_not_inferred():
    # 5 → 9 across two unnumbered pages: one page short
    res = validate_page_numbers(_arabic(5, None, None, 9, 10))
    assert res[1]["status"] == "unknown"
    assert res[2]["status"] == "unknown"
    assert res[0]["status"] == "suspect"   # its only next-side anchors disagree
    assert res[3]["status"] == "suspect"


def test_single_misread_flags_only_itself():
    statuses = _statuses(_arabic(10, 11, 99, 13, 14))
    assert statuses == ["verified", "verified", "suspect", "verified", "verified"]


def test_missing_scan_flags_the_boundary_pages():
    """Pages 11 and 13 with page 12's scan missing: both sides of the hole
    must come out suspect (nearest-anchor-one-side logic would miss this)."""
    statuses = _statuses(_arabic(10, 11, 13, 14))
    assert statuses == ["verified", "suspect", "suspect", "verified"]


def test_duplicated_scan_flags_both_copies():
    statuses = _statuses(_arabic(10, 11, 11, 12))
    assert statuses == ["verified", "suspect", "suspect", "verified"]


def test_roman_and_arabic_are_independent_sequences():
    detections = [
        {"number": 4, "kind": "roman", "confidence": 0.9},   # iv
        {"number": 5, "kind": "roman", "confidence": 0.9},   # v
        {"number": 1, "kind": "arabic", "confidence": 0.9},
        {"number": 2, "kind": "arabic", "confidence": 0.9},
    ]
    assert _statuses(detections) == ["verified"] * 4


def test_lone_number_is_unknown_not_verified():
    res = validate_page_numbers(_arabic(None, 42, None))
    assert res[1]["status"] == "unknown"


def test_positions_override_for_sampled_folders():
    """Non-contiguous samples (every ~20th scan) validate against their real
    scan positions, not their list order."""
    detections = _arabic(100, 120, 140)
    assert _statuses(detections, positions=[0, 20, 40]) == ["verified"] * 3
    assert _statuses(detections, positions=[0, 1, 2]) == \
        ["suspect", "suspect", "suspect"]


def test_unnumbered_run_at_book_start_is_unknown():
    res = validate_page_numbers(_arabic(None, None, 1, 2))
    assert [r["status"] for r in res] == \
        ["unknown", "unknown", "verified", "verified"]


def test_neighbouring_misreads_do_not_fail_a_correct_page():
    """Liberating Romans 181 to 187: footnote numbers and lost first digits
    around correctly read pages."""
    from pipeline.book.page_numbers import resolve_page_numbers
    numbers = list(range(150, 180))
    for i, misread in ((12, 70), (13, 9), (15, 55), (16, 3)):
        numbers[i] = misread
    res = resolve_page_numbers([[_cand(n)] for n in numbers])
    assert [r["number"] for r in res] == list(range(150, 180))
    assert {r["status"] for r in (res[11], res[14], res[17])} == {"verified"}
    assert {res[i]["status"] for i in (12, 13, 15, 16)} == {"inferred"}


def test_run_of_lost_first_digits_is_restored():
    """Liberating Romans 124 to 128 read 12 to 16 for pages 112 to 116, which
    agree with each other but not with the book."""
    from pipeline.book.page_numbers import resolve_page_numbers
    numbers = list(range(100, 130))
    numbers[12:17] = [12, 13, 14, 15, 16]
    res = resolve_page_numbers([[_cand(n)] for n in numbers])
    assert [r["number"] for r in res] == list(range(100, 130))
    assert {r["status"] for r in res} == {"verified"}


def test_last_numbered_page_before_an_index_is_verified():
    # Elect in the Son 240: only index entries follow
    statuses = _statuses(_arabic(236, 237, 238, 239, 240, 23, 117, 65))
    assert statuses[4] == "verified"
    assert statuses[5:] == ["suspect"] * 3


def test_a_few_footnote_numbers_do_not_outvote_the_book():
    """Middle Knowledge 302 to 306: three footnote numbers in a row, then
    only two real page numbers up to the end."""
    numbers = [*range(260, 291), None, 11, 12, 13, None, 296, 297]
    statuses = _statuses(_arabic(*numbers))
    assert statuses[:31] == ["verified"] * 31
    assert statuses[32] == statuses[34] == "suspect"


def test_footnote_numbers_before_page_one_do_not_flag_it():
    """Middle Knowledge 35 and 36: 45 and 46 are the only arabic numbers in
    the front matter, and page 1 has a footnote 2."""
    from pipeline.book.page_numbers import resolve_page_numbers
    pages = [[_cand(45)], [_cand(46)], [], [], [_cand(2), _cand(1)]] \
        + [[_cand(n)] for n in range(2, 40)]
    res = resolve_page_numbers(pages)
    assert [r["number"] for r in res[4:]] == list(range(1, 40))
    assert {r["status"] for r in res[4:]} == {"verified"}


@pytest.mark.parametrize("after", [2, 3, 4, 6])
def test_a_missing_scan_near_the_end_is_still_reported(after):
    """Few pages share the new count there, too few to have a vote."""
    numbers = [*range(1, 41), *range(42, 42 + after)]
    statuses = _statuses(_arabic(*numbers))
    assert statuses[39] == statuses[40] == "suspect"


@pytest.mark.parametrize("after", [2, 4])
def test_a_page_scanned_twice_near_the_end_is_still_reported(after):
    numbers = [*range(1, 41), *range(40, 41 + after)]
    statuses = _statuses(_arabic(*numbers))
    assert statuses[39] == statuses[40] == "suspect"


def test_wider_window_still_reports_a_missing_scan():
    numbers = list(range(1, 21)) + list(range(22, 41))
    statuses = _statuses(_arabic(*numbers))
    assert [i for i, s in enumerate(statuses) if s != "verified"] == [19, 20]


def test_pages_scanned_twice_are_named():
    """The Book of Why: scans 256 and 257 repeat 254 and 255."""
    from pipeline.book.page_numbers import resolve_page_numbers
    numbers = [240, 241, 242, 243, 244, 245, 244, 245, 246, 247, 248, 249]
    res = resolve_page_numbers([[_cand(n)] for n in numbers])
    assert {i: r["duplicate_of"] for i, r in enumerate(res)
            if r.get("duplicate_of") is not None} == {4: 6, 5: 7, 6: 4, 7: 5}
    assert res[5]["status"] == res[6]["status"] == "suspect"
    assert res[3]["status"] == res[8]["status"] == "verified"


def test_swapped_scans_are_not_explained_away():
    from pipeline.book.page_numbers import resolve_page_numbers
    numbers = [10, 11, 12, 13, 15, 14, 16, 17, 18, 19]
    res = resolve_page_numbers([[_cand(n)] for n in numbers])
    assert [r["status"] for r in res][4:6] == ["suspect", "suspect"]


def test_duplicates_are_named_by_page_index():
    from pipeline.book.page_numbers import entries_for, store_page_number
    pages = [{"index": 7}, {"index": 9}]
    out = entries_for(pages, [{"number": 1, "status": "suspect",
                               "duplicate_of": 1}, {"number": 2}])
    assert out[0]["duplicate_of"] == 9 and out[0]["index"] == 7
    assert store_page_number(out[1])["duplicate_of"] is None


# ── Candidate fallback (resolve_page_numbers) ──────────────────────────────────

def _cand(n, conf=0.9, kind="arabic", source="footer"):
    return {"number": n, "kind": kind, "confidence": conf, "source": source}


def test_resolve_prefers_sequence_consistent_alternate():
    """Chapter opener: the big chapter numeral ("3") outscores the true page
    number (47) in the footer; validation must pick the fitting alternate."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = [
        [_cand(46)],
        [_cand(3, conf=1.0, source="header"), _cand(47)],
        [_cand(48)],
    ]
    res = resolve_page_numbers(candidates)
    assert [r["number"] for r in res] == [46, 47, 48]
    assert [r["status"] for r in res] == ["verified"] * 3


def test_resolve_corrected_page_unblocks_its_neighbour():
    """Fixing one page via an alternate must let the re-validation verify a
    neighbour that the bad primary had made suspect."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = [
        [_cand(10)],
        [_cand(99, conf=1.0), _cand(11)],
        [_cand(12)],
        [_cand(13)],
    ]
    res = resolve_page_numbers(candidates)
    assert [r["number"] for r in res] == [10, 11, 12, 13]
    assert all(r["status"] == "verified" for r in res)


def test_resolve_drops_chapter_numeral_on_unnumbered_opener():
    """Chapter opener that prints no page number: the chapter numeral ("5")
    is the only candidate, but the sequence around the page is intact, so
    the numeral is dropped and the page number inferred."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = [
        [_cand(88)],
        [_cand(5, conf=1.0, source="header")],
        [_cand(90)],
    ]
    res = resolve_page_numbers(candidates)
    assert res[1]["status"] == "inferred"
    assert res[1]["number"] == 89
    assert [r["status"] for r in (res[0], res[2])] == ["verified", "verified"]


def test_resolve_cannot_drop_away_a_duplicated_scan():
    """A duplicated scan is a real defect: dropping its number must not make
    it inferable, so it stays suspect."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = [[_cand(10)], [_cand(11)], [_cand(11)], [_cand(12)]]
    res = resolve_page_numbers(candidates)
    assert {res[1]["status"], res[2]["status"]} == {"suspect"}


def test_resolve_noise_in_intact_sequence_is_inferred():
    """A bogus number mid-sequence with no fitting alternate is noise: drop
    it and infer from the intact pages around it."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = [
        [_cand(10)],
        [_cand(99, conf=1.0), _cand(55)],   # neither candidate fits
        [_cand(12)],
    ]
    res = resolve_page_numbers(candidates)
    assert res[1]["status"] == "inferred"
    assert res[1]["number"] == 11
    assert res[0]["status"] == "verified"


def test_resolve_keeps_suspect_at_book_end():
    """Trailing pages (an index) with implausible numbers and no following
    anchor cannot be inferred: they stay suspect for eyeballing."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = [
        [_cand(195)],
        [_cand(196)],
        [_cand(100, conf=1.0), _cand(163)],  # index page, content numbers
    ]
    res = resolve_page_numbers(candidates)
    assert res[2]["status"] == "suspect"
    assert res[0]["status"] == "verified"


def _headers(*nums, kind="arabic"):
    return [[_cand(n, kind=kind, source="header")] for n in nums]


def test_footnote_numbers_that_count_up_like_pages_are_ignored():
    """Middle Knowledge 303 to 307: footnotes 11, 12 and 13 at the foot of
    three pages in a row, in a book with its page numbers at the top."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = _headers(*range(230, 269)) \
        + [[], [_cand(11), _cand(196), _cand(10)], [_cand(12)], [_cand(13)], []] \
        + _headers(274) + [[_cand(15)]] + _headers(276)
    res = resolve_page_numbers(candidates)
    assert [r["number"] for r in res] == list(range(230, 277))
    assert {r["status"] for r in res[39:44]} == {"inferred"}


def test_footnote_numbers_in_the_front_matter_are_ignored():
    """Middle Knowledge 27 and 28: footnotes 45 and 46 on xxvii and xxviii."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = _headers(*range(20, 27), kind="roman") \
        + [[_cand(45)], [_cand(46)]] + _headers(29, 30, kind="roman") \
        + _headers(*range(1, 40))
    res = resolve_page_numbers(candidates)
    assert [(r["number"], r["kind"], r["status"]) for r in res[7:9]] \
        == [(27, "roman", "inferred"), (28, "roman", "inferred")]


def test_chapter_openings_may_print_the_number_in_the_other_place():
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = _headers(*range(1, 41))
    candidates[19] = [_cand(20)]
    candidates[39] = [_cand(40)]
    assert {r["status"] for r in resolve_page_numbers(candidates)} == {"verified"}


def test_missing_scan_before_a_chapter_opening_is_still_reported():
    """The only page beyond the gap prints its number in the other place."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = _headers(*range(1, 41)) + [[_cand(42)]]
    res = resolve_page_numbers(candidates)
    assert res[40]["number"] == 42 and res[40]["status"] == "suspect"


def test_book_without_a_usual_place_keeps_all_numbers():
    """Too little to go by: numbers read at the top and at the bottom alike."""
    from pipeline.book.page_numbers import resolve_page_numbers

    candidates = [[_cand(n, source="header" if n % 2 else "footer")]
                  for n in range(1, 41)] + [[_cand(n)] for n in (90, 91, 92)]
    res = resolve_page_numbers(candidates)
    assert {r["status"] for r in res[:38]} == {"verified"}
    assert [r["number"] for r in res[40:]] == [90, 91, 92]


# ── The pages before the first number ─────────────────────────────────────────

def _resolved(numbers, **kwargs):
    from pipeline.book.page_numbers import resolve_page_numbers
    res = resolve_page_numbers([[_cand(n)] if n else [] for n in numbers],
                               **kwargs)
    return [(r["number"], r["status"]) for r in res]


def test_front_pages_are_inferred_when_the_count_starts_at_the_first_scan():
    """Elect in the Son: the first six pages have no number, the seventh scan
    is page 7. Nothing can be missing before it."""
    res = _resolved([None] * 6 + [7, 8, 9])
    assert res[:6] == [(n, "inferred") for n in range(1, 7)]
    # The same behind a cover, which is no page
    res = _resolved([None] * 7 + [7, 8, 9], first=1)
    assert res[0] == (None, "unknown")
    assert res[1:7] == [(n, "inferred") for n in range(1, 7)]


@pytest.mark.parametrize("numbers", [
    [None] * 5 + [7, 8, 9, 10],             # a scan is missing
    [None] * 7 + [7, 8, 9, 10],             # one was scanned twice
    [None] * 6 + [7, 8],                    # too few to rely on
    [None] * 6 + [7, 8, 10, 11, 12],        # a break right after the start
    [None, None, 2, None, None, None, 7, 8, 9, 10],     # a number that differs
])
def test_front_pages_stay_unconfirmed_otherwise(numbers):
    assert _resolved(numbers)[0] == (None, "unknown")


def test_front_pages_of_a_sample_are_not_inferred():
    res = _resolved([None, None, 41, 61, 81],
                    positions=[0, 20, 40, 60, 80])
    assert res[0] == (None, "unknown")


# ── Verify worker process ──────────────────────────────────────────────────────

def test_compute_page_numbers_runs_in_worker_process(tmp_path):
    """compute_page_numbers executes in the persistent verify subprocess.
    Cached detections are pre-written so the worker replays them without
    loading the OCR reader."""
    import json
    import numpy as np
    from PIL import Image
    from pipeline.runner import compute_page_numbers

    cache = tmp_path / ".unshelve"
    cache.mkdir()
    pages = []
    for i, num in enumerate((10, 11, 12)):
        stem = f"image{i}"
        Image.fromarray(np.full((40, 30, 3), 230, dtype=np.uint8)).save(
            cache / f"{stem}_crop.png")
        (cache / f"{stem}_pagenum.json").write_text(json.dumps({
            "candidates": [{"number": num, "kind": "arabic",
                            "confidence": 0.9, "source": "footer"}]}))
        pages.append({"index": i, "filename": f"{stem}.jpg"})

    entries = compute_page_numbers(tmp_path, pages)
    assert [e["number"] for e in entries] == [10, 11, 12]
    assert all(e["status"] == "verified" for e in entries)


# ── Live OCR detection ─────────────────────────────────────────────────────────

def _page_with_footer_number(text: str) -> np.ndarray:
    import cv2
    page = np.full((800, 600, 3), 235, dtype=np.uint8)
    for y in range(80, 640, 28):                       # body "text" lines
        page[y:y + 10, 60:540] = 60
    cv2.putText(page, text, (280, 762), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (30, 30, 30), 2, cv2.LINE_AA)     # centred footer number
    return page


def test_detect_page_number_footer_arabic():
    from pipeline.book.page_numbers import detect_page_number

    det = detect_page_number(_page_with_footer_number("214"))
    assert det is not None
    assert det["kind"] == "arabic"
    assert det["number"] == 214
    assert det["source"] == "footer"


@pytest.mark.parametrize("place", ["foot", "head"])
def test_detect_a_single_digit_at_the_edge_of_the_crop(place):
    """Elect in the Son 7 and 9: a lone digit that touches the edge of the
    crop, which the text detector does not see."""
    import cv2
    from pipeline.book.page_numbers import detect_page_number

    page = np.full((2050, 1424, 3), (222, 214, 218), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_COMPLEX
    for y in range(140, 1960, 58):
        cv2.putText(page, "the present volume whose concern for the stewardship",
                    (12, y), font, 1.45, (30, 30, 30), 2, cv2.LINE_AA)
    if place == "foot":
        cv2.putText(page, "7", (1258, 2048), font, 1.3, (30, 30, 30), 2,
                    cv2.LINE_AA)
    else:
        cv2.putText(page, "PREFACE", (600, 32), font, 1.1, (30, 30, 30), 2,
                    cv2.LINE_AA)
        cv2.putText(page, "9", (1396, 32), font, 1.3, (30, 30, 30), 2,
                    cv2.LINE_AA)
    found = detect_page_number(page)
    assert found is not None
    assert found["number"] == {"foot": 7, "head": 9}[place]
    assert found["source"] == {"foot": "footer", "head": "header"}[place]


def test_only_a_mark_apart_from_the_line_is_a_lone_mark():
    from pipeline.book.page_numbers import _lone_marks

    def strip(*marks):
        out = np.full((240, 1400), 225, dtype=np.uint8)
        out[0:28, 0:1400:20] = 30           # a line of the text above
        for left, right in marks:
            out[200:228, left:right] = 30
        return out

    def found(*marks):
        return sorted(round(l, -1) for l, *_ in
                      _lone_marks(strip(*marks), 2000, True))
    assert found((1250, 1266)) == [1250]
    assert found((10, 26), (600, 900)) == [10]
    assert found((600, 900)) == []                      # a footer, no number
    assert found((10, 200), (212, 228)) == []           # the end of a line
    assert found((10, 26), (600, 900), (1300, 1316)) == [10, 1300]
