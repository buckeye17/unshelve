"""Page-number detection and book-level continuity verification.

Not a registry stage: detection OCRs each page's cropped image, and
verification is arithmetic over the whole book's scan sequence, so this
runs as one pass after a batch (see runner.process_all) instead of per
page inside the pipeline.

A page's number is *verified* when BOTH sides of it agree with the scan
order: number m at scan position j and number n at position i must
satisfy ``n - m == i - j``.  That covers immediate neighbours (n±1) and
anchors several pages away across runs of unnumbered pages.  A side with
no numbered page at all (start/end of book) is vacuously consistent, and
each side may skip one disagreeing anchor (a lone OCR misread must not
flag its correct neighbours — the misread itself fails both sides).  A
missing or duplicated scan breaks one side of each page around it, so
those pages come out *suspect*.  Unnumbered pages enclosed by two
agreeing anchors get an *inferred* number; a number with no anchors
anywhere is *unknown*, as are unnumbered pages outside agreeing anchors.
The pages before the first number are inferred too when the count, followed
back from there, starts with page 1 on the book's first scan: with a scan
missing or repeated among them it would start with another number.

Several misreads in a row (footnote numbers, index entries) would fail
their correct neighbours that way, so a side whose nearest anchors
disagree is put to a vote over a wider window: a long run of agreeing
pages outvotes scattered misreads. A real break in the scans is not
outvoted, because everything beyond it agrees on another count. A count that
only a few pages in the whole book share has no vote, unless it is as close to
the page's own as a missing or repeated scan would make it.

Most books print their page numbers in one place, at the top or at the bottom.
A number from the other place (a footnote number at the foot of a page) is
ignored unless it is close to the book's count, as on a chapter opening that
has its page number at the bottom.

Pages scanned twice are named as such (``duplicate_of``) when both copies
carry the same number and each fits in with its own neighbours.
Arabic and roman numerals form independent sequences (front matter
restarts the count).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

# Fraction of the cropped page height searched at the top and bottom for a
# page number, and the minimum OCR confidence for a candidate token.
_BAND_FRAC = 0.12
_MIN_OCR_CONFIDENCE = 0.3

_ARABIC_RE = re.compile(r"^\d{1,4}$")
# Strict roman form so OCR misreads like "ill" or "cli" are rejected.
_ROMAN_RE = re.compile(
    r"^(m{0,3})(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def _load_reader():
    from pipeline.stages.ocr.easyocr_tool import load_reader
    return load_reader("en")


# ── Numeral parsing ────────────────────────────────────────────────────────────

def roman_to_int(token: str) -> int | None:
    t = token.lower()
    if not t or not _ROMAN_RE.match(t):
        return None
    total, prev = 0, 0
    for ch in reversed(t):
        v = _ROMAN_VALUES[ch]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total or None


def int_to_roman(n: int) -> str:
    out = []
    for value, glyph in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
                         (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
                         (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out.append(glyph)
            n -= value
    return "".join(out)


def classify_token(text: str) -> tuple[str, int] | None:
    """Return ("arabic"|"roman", value) when *text* is a plausible page
    number token, else None."""
    t = text.strip().strip(".,:;|[](){}")
    if _ARABIC_RE.match(t):
        value = int(t)
        return ("arabic", value) if value >= 1 else None
    value = roman_to_int(t)
    if value is not None:
        return "roman", value
    return None


# ── Per-page detection ─────────────────────────────────────────────────────────

_MAX_CANDIDATES = 3

# The text detector often misses a single digit that stands by itself, most of
# all at the very edge of the crop. So the outermost line of the page is also
# searched for a mark apart from the rest, and that is read directly. Heights
# of the line are in shares of a full page's height, which a short page's crop
# does not have but its width tells; the others are in line heights.
_PAGE_ASPECT = 1.5
_LONE_HEIGHT = (0.006, 0.03)
_LONE_MAX_WIDTH = 4.0
_LONE_MIN_GAP = 1.5
_LONE_MIN_CONFIDENCE = 0.6
# Dust and bits of a picture read as a single letter. As a page number these
# would be 100, 500 and 1000.
_LONE_NEVER = {"c", "d", "m"}


def _lone_marks(strip: np.ndarray, page_h: int, from_bottom: bool,
                ) -> list[tuple[int, int, int, int]]:
    """Boxes (left, top, right, bottom) of what could be a page number in the
    outermost line of *strip* (grey): a narrow mark at either end of the line,
    clear of the rest of it."""
    import cv2
    from pipeline.stages.crop.tight_text_crop import _ink_mask
    # The crop ends at the letters: give them paper to stand on
    pad = 16
    ink = _ink_mask(cv2.copyMakeBorder(
        strip, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
        value=float(np.percentile(strip, 75))))
    reach = max(5, int(_LONE_HEIGHT[0] * page_h))
    words = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                             np.ones((1, reach), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(words, connectivity=8)
    low, high = (share * page_h for share in _LONE_HEIGHT)
    boxes = [(x - pad, y - pad, x + bw - pad, y + bh - pad)
             for x, y, bw, bh, _ in stats[1:].tolist()]
    tall = [b for b in boxes if low <= b[3] - b[1] <= high]
    if not tall:
        return []
    outer = max(tall, key=lambda b: b[3]) if from_bottom \
        else min(tall, key=lambda b: b[1])
    line = sorted(b for b in boxes if b[1] < outer[3] and b[3] > outer[1]
                  and b[3] - b[1] >= low / 2)
    line_h = max(b[3] - b[1] for b in line)
    if line_h > high:
        return []
    found = []
    for k in {0, len(line) - 1}:
        l, t, r, b = line[k]
        gaps = [abs(l - line[k - 1][2])] if k else \
            [abs(line[1][0] - r)] if len(line) > 1 else []
        if b - t >= low and r - l <= _LONE_MAX_WIDTH * line_h \
                and all(gap >= _LONE_MIN_GAP * line_h for gap in gaps):
            found.append((l, t, r, b))
    return found


def _read_mark(reader, strip: np.ndarray, box: tuple) -> tuple[str, float]:
    """(text, confidence) of the mark in *box* of *strip*, read without the
    text detector and on paper that goes on around it."""
    import cv2
    l, t, r, b = box
    space = max(4, (b - t) // 4)
    l0, t0 = max(0, l - space), max(0, t - space)
    part = strip[t0:b + space, l0:r + space]
    part = cv2.copyMakeBorder(
        part, space, space, space, space, cv2.BORDER_CONSTANT,
        value=float(np.percentile(strip, 75)))
    h, w = part.shape
    results = reader.recognize(part, horizontal_list=[[0, w, 0, h]],
                               free_list=[])
    return (results[0][1], float(results[0][2])) if results else ("", 0.0)


def detect_candidates(image: np.ndarray) -> list[dict]:
    """OCR the header and footer bands of a cropped page and return up to
    _MAX_CANDIDATES page-number candidates, best first, each
    {"number", "kind", "confidence", "source"}.

    Candidates are scored by OCR confidence plus closeness to the outer
    edge of the page (numbers sit in the outermost header/footer line);
    arabic beats roman at equal footing (running heads occasionally OCR as
    a stray roman letter).  A number that the text detector misses is looked
    for by itself (see _lone_marks).  Several candidates are kept because a
    chapter opener's big chapter numeral can outscore the true page number in
    the footer — sequence validation picks the candidate that fits.
    """
    import cv2
    h = image.shape[0]
    band_h = max(24, int(_BAND_FRAC * h))
    reader = _load_reader()

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 \
        else image
    scored: list[tuple[float, dict]] = []
    for source, strip, from_bottom in (
        ("header", image[:band_h], False),
        ("footer", image[h - band_h:], True),
    ):
        try:
            results = reader.readtext(np.ascontiguousarray(strip), paragraph=False)
            results = [([p[1] for p in bbox], text, conf)
                       for bbox, text, conf in results]
            if not any(conf >= _LONE_MIN_CONFIDENCE and classify_token(text)
                       for _, text, conf in results):
                part = gray[:band_h] if not from_bottom else gray[h - band_h:]
                page_h = max(h, int(_PAGE_ASPECT * image.shape[1]))
                for box in _lone_marks(part, page_h, from_bottom):
                    text, conf = _read_mark(reader, part, box)
                    if conf >= _LONE_MIN_CONFIDENCE \
                            and text.strip().lower() not in _LONE_NEVER:
                        results.append(([box[1], box[3]], text, conf))
        except Exception:
            continue
        for rows, text, conf in results:
            if conf < _MIN_OCR_CONFIDENCE:
                continue
            token = classify_token(text)
            if token is None:
                continue
            kind, number = token
            cy = float(np.mean(rows))
            edge_dist = (band_h - cy) if from_bottom else cy
            edge_score = 1.0 - min(1.0, max(0.0, edge_dist / band_h))
            score = float(conf) + 0.5 * edge_score + (0.25 if kind == "arabic" else 0.0)
            scored.append((score, {"number": number, "kind": kind,
                                   "confidence": round(float(conf), 3),
                                   "source": source}))

    scored.sort(key=lambda s: s[0], reverse=True)
    out: list[dict] = []
    for _, cand in scored:
        if any(c["number"] == cand["number"] and c["kind"] == cand["kind"]
               for c in out):
            continue
        out.append(cand)
        if len(out) == _MAX_CANDIDATES:
            break
    return out


def detect_page_number(image: np.ndarray) -> dict | None:
    """The single best page-number candidate (see detect_candidates)."""
    candidates = detect_candidates(image)
    return candidates[0] if candidates else None


# ── Sequence validation (pure arithmetic) ─────────────────────────────────────

# Anchors looked at on each side when the nearest two disagree, and how many
# of them must agree with a page for the vote to confirm it.
_VOTE_WINDOW = 12
_VOTE_MIN = 3
# A count found on fewer pages than this in the whole book is no rival in the
# vote: footnote numbers read on neighbouring pages agree with each other too.
# Unless it is within _MISPLACED_RANGE of the page's own count: then it may be
# the few pages beyond a missing or repeated scan.
_RIVAL_MIN_PAGES = 5
# A page whose own count is the book's (found on this many pages) needs fewer
# supporters on a side.
_BOOK_COUNT_PAGES = 20
_VOTE_MIN_BOOK_COUNT = 2
# A number may be replaced by an inferred one only when it is further than
# this from the expected number: a misplaced or duplicated scan carries a
# number close to its neighbours', and must stay flagged.
_MISPLACED_RANGE = 12
# A number that lost its first digit is restored when this many pages within
# the window agree on the full one.
_LOST_DIGIT_WINDOW = 15
_LOST_DIGIT_SUPPORT = 8
# How far apart the two copies of a page scanned twice may lie, and how near
# another page must be to back each copy's number.
_DUPLICATE_RANGE = 12
_DUPLICATE_SUPPORT = 3
# Verified pages that must agree on the count before the unnumbered pages at the
# start of the book are inferred from it.
_COUNT_BACK_SUPPORT = 3
# A book has a usual place for its page numbers when this share of the numbers
# that follow its count is found there.
_USUAL_PLACE_SHARE = 0.8


def validate_page_numbers(detections: list[dict | None],
                          positions: list[int] | None = None) -> list[dict]:
    """Turn per-page detections into per-page statuses.

    *positions* maps each entry to its scan position; it defaults to the
    list order (the app's page order).  The check harness passes
    filename-derived positions for non-contiguous sample folders.
    """
    n = len(detections)
    pos = list(positions) if positions is not None else list(range(n))
    numbered = [(i, d["kind"], d["number"]) for i, d in enumerate(detections)
                if d and d.get("number") is not None]
    book_votes = Counter((k, m - pos[i]) for i, k, m in numbered)

    def _nearest(i: int, kind: str | None, forward: bool, count: int = 1):
        it = numbered if forward else reversed(numbered)
        found = []
        for j, k, m in it:
            if (j > i if forward else j < i) and (kind is None or k == kind):
                found.append((j, k, m))
                if len(found) == count:
                    break
        return found

    def _side_ok(i: int, kind: str, num: int, forward: bool) -> bool | None:
        """True/False: this side's anchors agree/disagree with the scan
        order; None: nothing on this side to compare with (fine)."""
        anchors = _nearest(i, kind, forward, count=_VOTE_WINDOW)
        if not anchors:
            return None
        offsets = [m - pos[j] for j, _, m in anchors]
        own = num - pos[i]
        if own in offsets[:2]:
            return True
        votes = Counter(offsets)
        support = votes.pop(own, 0)
        rival = max((v for offset, v in votes.items()
                     if book_votes[kind, offset] >= _RIVAL_MIN_PAGES
                     or abs(offset - own) <= _MISPLACED_RANGE), default=0)
        needed = _VOTE_MIN_BOOK_COUNT \
            if book_votes[kind, own] >= _BOOK_COUNT_PAGES else _VOTE_MIN
        if support >= needed and support > rival:
            return True
        if rival <= 1 and not support:
            # Scattered numbers that agree with nothing, not even each other
            # (an index at the end of the book). They say nothing about a
            # page that its other side confirms.
            other = [m - pos[j] for j, _, m in
                     _nearest(i, kind, not forward, count=_VOTE_WINDOW)]
            if other.count(own) >= _VOTE_MIN:
                return None
        return False

    results: list[dict] = []
    for i, det in enumerate(detections):
        if det and det.get("number") is not None:
            kind, num = det["kind"], det["number"]
            prev_ok = _side_ok(i, kind, num, forward=False)
            next_ok = _side_ok(i, kind, num, forward=True)
            if prev_ok is None and next_ok is None:
                status = "unknown"   # nothing anywhere to verify against
            elif prev_ok is not False and next_ok is not False:
                status = "verified"
            else:
                status = "suspect"
            results.append({"number": num, "kind": kind,
                            "confidence": det.get("confidence"), "status": status})
        else:
            prev = _nearest(i, None, forward=False)
            nxt = _nearest(i, None, forward=True)
            if (prev and nxt and prev[0][1] == nxt[0][1]
                    and nxt[0][2] - prev[0][2] == pos[nxt[0][0]] - pos[prev[0][0]]):
                results.append({"number": prev[0][2] + (pos[i] - pos[prev[0][0]]),
                                "kind": prev[0][1], "confidence": None,
                                "status": "inferred"})
            else:
                results.append({"number": None, "kind": None,
                                "confidence": None, "status": "unknown"})
    return results


def resolve_page_numbers(candidates: list[list[dict]],
                         positions: list[int] | None = None,
                         first: int = 0) -> list[dict]:
    """Validate with candidate fallback: start from each page's best
    candidate; for every page that comes out suspect, try its alternates and
    keep the first one the sequence verifies.  Repeats until stable so a
    corrected page can in turn verify its neighbours.

    Fixes chapter openers: when the big chapter numeral outscores the true
    page number in the footer, an alternate candidate verifies; when the
    opener prints no page number at all, dropping the numeral lets the page
    be inferred from the intact sequence around it (a genuinely missing or
    duplicated scan breaks that arithmetic, so it cannot be dropped away).
    Pages with no fitting alternate (index, TOC) stay suspect.

    *first* is the list position of the book's first page (after a cover).
    """
    candidates = _without_stray_numbers(
        _with_lost_digits(candidates, positions), positions)
    chosen: list[dict | None] = [c[0] if c else None for c in candidates]
    for _ in range(3):
        results = validate_page_numbers(chosen, positions)
        improved = False
        for i, res in enumerate(results):
            if res["status"] != "suspect":
                continue
            for alt in candidates[i][1:] + [None]:
                trial = list(chosen)
                trial[i] = alt
                status = validate_page_numbers(trial, positions)[i]["status"]
                if status == "verified" or (alt is None and status == "inferred"):
                    chosen[i] = alt
                    improved = True
                    break
        if not improved:
            break
    results = validate_page_numbers(chosen, positions)
    _infer_past_misreads(results, positions)
    if positions is None:       # else a sample of the book, without its start
        _infer_front(results, first)
    _mark_duplicates(results, positions)
    return results


def _with_lost_digits(candidates: list[list[dict]],
                      positions: list[int] | None) -> list[list[dict]]:
    """*candidates* with 112 put first on a page where 12 was read but the
    pages around count up to 112. OCR loses the first digit of narrow "1"s
    on whole runs of pages, and such a run agrees with itself."""
    pos = positions if positions is not None else range(len(candidates))
    offsets = [Counter({(c["kind"], c["number"] - pos[i]) for c in cands})
               for i, cands in enumerate(candidates)]
    out = []
    for i, cands in enumerate(candidates):
        near = sum(offsets[max(0, i - _LOST_DIGIT_WINDOW):
                           i + _LOST_DIGIT_WINDOW + 1], Counter())
        restored = []
        for (kind, offset), votes in near.most_common(2):
            expected = pos[i] + offset
            if kind != "arabic" or votes < _LOST_DIGIT_SUPPORT or expected < 110 \
                    or any(c["kind"] == kind and c["number"] == expected
                           for c in cands):
                continue
            restored += [{**c, "number": expected} for c in cands
                         if c["kind"] == kind and c["number"] >= 10
                         and str(expected)[1:] == str(c["number"])]
        out.append(restored[:1] + list(cands))
    return out


def _without_stray_numbers(candidates: list[list[dict]],
                           positions: list[int] | None) -> list[list[dict]]:
    """*candidates* without the numbers that are neither where the book prints
    its page numbers nor close to its count. Footnote numbers can go up by one
    from page to page just as page numbers do, and then confirm each other."""
    pos = positions if positions is not None else range(len(candidates))
    places: dict[tuple, Counter] = {}
    for i, cands in enumerate(candidates):
        for c in cands:
            places.setdefault((c["kind"], c["number"] - pos[i]),
                              Counter())[c.get("source")] += 1

    # Per kind: the front matter may print its roman numerals elsewhere.
    usual, counts = {}, {}
    for kind in ("arabic", "roman"):
        total = sum((found for (k, _), found in places.items()
                     if k == kind and found.total() >= _BOOK_COUNT_PAGES),
                    Counter())
        for place, pages in total.most_common(1):
            if place and pages >= _USUAL_PLACE_SHARE * total.total():
                usual[kind] = place
                counts[kind] = [offset for (k, offset), found in places.items()
                                if k == kind
                                and found[place] >= _RIVAL_MIN_PAGES]

    def keep(i: int, c: dict) -> bool:
        kind = c["kind"]
        return kind not in usual or c.get("source") in (None, usual[kind]) \
            or any(abs(c["number"] - pos[i] - offset) <= _MISPLACED_RANGE
                   for offset in counts[kind])

    return [[c for c in cands if keep(i, c)]
            for i, cands in enumerate(candidates)]


def _infer_past_misreads(results: list[dict],
                         positions: list[int] | None) -> None:
    """Infer the pages between two verified ones whose numbers fit the scan
    count, in place. Covers neighbouring misreads, which the page-by-page
    fallback cannot: each one hides the intact sequence from the other."""
    pos = positions if positions is not None else range(len(results))
    verified = [i for i, r in enumerate(results) if r["status"] == "verified"]
    for a, b in zip(verified, verified[1:]):
        ra, rb = results[a], results[b]
        if b - a < 2 or ra["kind"] != rb["kind"] \
                or rb["number"] - ra["number"] != pos[b] - pos[a]:
            continue
        between = {i: ra["number"] + pos[i] - pos[a] for i in range(a + 1, b)}
        if any(results[i]["number"] is not None
               and results[i]["kind"] == ra["kind"]
               and abs(results[i]["number"] - n) <= _MISPLACED_RANGE
               for i, n in between.items()):
            continue
        for i, n in between.items():
            results[i] = {"number": n, "kind": ra["kind"],
                          "confidence": None, "status": "inferred"}


def _infer_front(results: list[dict], first: int) -> None:
    """Infer the unnumbered pages at the start of the book, in place, when the
    count followed back from the first number makes the page at *first* page 1.
    """
    start = next((i for i, r in enumerate(results)
                  if r["number"] is not None), None)
    if start is None or start <= first \
            or results[start]["status"] != "verified":
        return
    kind = results[start]["kind"]
    agreeing = sum(r["status"] == "verified" and r["kind"] == kind
                   and r["number"] - i == 1 - first
                   for i, r in enumerate(results))
    if results[start]["number"] - start != 1 - first \
            or agreeing < _COUNT_BACK_SUPPORT:
        return
    for i in range(first, start):
        results[i] = {"number": 1 + i - first, "kind": kind,
                      "confidence": None, "status": "inferred"}


def _mark_duplicates(results: list[dict],
                     positions: list[int] | None) -> None:
    """Set ``duplicate_of`` (list position of the other copy) on both copies
    of every page that was scanned twice, in place."""
    pos = positions if positions is not None else range(len(results))

    def fits_in(i: int) -> bool:
        """Another page close by continues this page's count."""
        near = range(max(0, i - _DUPLICATE_SUPPORT),
                     min(len(results), i + _DUPLICATE_SUPPORT + 1))
        return any(j != i and results[j]["kind"] == results[i]["kind"]
                   and results[j]["number"] is not None
                   and results[j]["number"] - pos[j]
                   == results[i]["number"] - pos[i] for j in near)

    last: dict[tuple, int] = {}
    for i, res in enumerate(results):
        if res["number"] is None:
            continue
        key = (res["kind"], res["number"])
        j = last.get(key)
        if j is not None and pos[i] - pos[j] <= _DUPLICATE_RANGE \
                and fits_in(i) and fits_in(j):
            res["duplicate_of"], results[j]["duplicate_of"] = j, i
        last[key] = i


# ── Book pass over the cache ───────────────────────────────────────────────────

def _cached_or_detect(cache, filename: str) -> list[dict]:
    """Page-number candidates from the cached cropped image, reusing the
    per-page JSON unless the crop output is newer than it."""
    crop_path = cache.stage_path(filename, "crop")
    if not crop_path.exists():
        return []
    pn_path = cache.page_number_path(filename)
    if pn_path.exists() and pn_path.stat().st_mtime >= crop_path.stat().st_mtime:
        data = cache.load_page_number(filename)
        if data is not None and "candidates" in data:
            return data["candidates"] or []
    image = cache.load_image(crop_path)
    candidates = detect_candidates(image) if image is not None else []
    cache.save_page_number(filename, {"candidates": candidates})
    return candidates


def page_number_entries(input_dir: str | Path, pages: list[dict],
                        progress=None) -> list[dict]:
    """Detect (cached) and validate page numbers for *pages* (dicts with
    "index" and "filename", in scan order).  Returns one entry per page:
    {"index", "number", "kind", "confidence", "status"}, plus
    "duplicate_of" (the other copy's index) for a page scanned twice and
    "cover" for a cover, which carries no page number: a number on it is a
    price or an ISBN.

    *progress* is called with the count of pages detected so far.
    """
    from store.cache import ImageCache

    cache = ImageCache(Path(input_dir) / ".unshelve")
    candidates: list[list[dict]] = []
    covers = set()
    for k, page in enumerate(pages):
        crop = (cache.load_transforms(page["filename"]) or {}).get("crop") or {}
        if (crop.get("params") or {}).get("cover"):
            covers.add(page["index"])
        candidates.append([] if page["index"] in covers else
                          _cached_or_detect(cache, page["filename"]))
        if progress:
            progress(k + 1)
    first = next((k for k, page in enumerate(pages)
                  if page["index"] not in covers), 0)
    entries = entries_for(pages, resolve_page_numbers(candidates, first=first))
    for entry in entries:
        entry["cover"] = entry["index"] in covers
    return entries


def entries_for(pages: list[dict], statuses: list[dict]) -> list[dict]:
    """*statuses* (one per page) with each page's own index, and duplicates
    named by index rather than by list position."""
    out = []
    for page, status in zip(pages, statuses):
        entry = {"index": page["index"], **status}
        if entry.get("duplicate_of") is not None:
            entry["duplicate_of"] = pages[entry["duplicate_of"]]["index"]
        out.append(entry)
    return out


def store_page_number(entry: dict) -> dict:
    """One page's entry as kept in the project."""
    return {key: entry.get(key) for key in
            ("number", "kind", "confidence", "duplicate_of")} \
        | {"status": entry.get("status") or "unknown"}
