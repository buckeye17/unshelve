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
Arabic and roman numerals form independent sequences (front matter
restarts the count).
"""
from __future__ import annotations

import re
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

_reader = None  # lazy module-level EasyOCR reader (one per process)


def _load_reader():
    global _reader
    if _reader is None:
        import easyocr
        from config import gpu_available
        _reader = easyocr.Reader(["en"], gpu=gpu_available(), verbose=False)
    return _reader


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


def detect_candidates(image: np.ndarray) -> list[dict]:
    """OCR the header and footer bands of a cropped page and return up to
    _MAX_CANDIDATES page-number candidates, best first, each
    {"number", "kind", "confidence", "source"}.

    Candidates are scored by OCR confidence plus closeness to the outer
    edge of the page (numbers sit in the outermost header/footer line);
    arabic beats roman at equal footing (running heads occasionally OCR as
    a stray roman letter).  Several candidates are kept because a chapter
    opener's big chapter numeral can outscore the true page number in the
    footer — sequence validation picks the candidate that fits.
    """
    h = image.shape[0]
    band_h = max(24, int(_BAND_FRAC * h))
    reader = _load_reader()

    scored: list[tuple[float, dict]] = []
    for source, strip, from_bottom in (
        ("header", image[:band_h], False),
        ("footer", image[h - band_h:], True),
    ):
        try:
            results = reader.readtext(np.ascontiguousarray(strip), paragraph=False)
        except Exception:
            continue
        for bbox, text, conf in results:
            if conf < _MIN_OCR_CONFIDENCE:
                continue
            token = classify_token(text)
            if token is None:
                continue
            kind, number = token
            cy = float(np.mean([p[1] for p in bbox]))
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
        """True/False: this side's nearest two anchors agree/disagree with
        the scan order; None: no anchor on this side (vacuously fine)."""
        anchors = _nearest(i, kind, forward, count=2)
        if not anchors:
            return None
        return any(num - m == pos[i] - pos[j] for j, _, m in anchors)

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
                         positions: list[int] | None = None) -> list[dict]:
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
    """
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
    return validate_page_numbers(chosen, positions)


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
    {"index", "number", "kind", "confidence", "status"}.

    *progress* is called with the count of pages detected so far.
    """
    from store.cache import ImageCache

    cache = ImageCache(Path(input_dir) / ".unshelve")
    candidates: list[list[dict]] = []
    for k, page in enumerate(pages):
        candidates.append(_cached_or_detect(cache, page["filename"]))
        if progress:
            progress(k + 1)
    statuses = resolve_page_numbers(candidates)
    return [{"index": page["index"], **st} for page, st in zip(pages, statuses)]
