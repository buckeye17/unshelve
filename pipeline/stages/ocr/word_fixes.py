"""Repair two slips PP-OCR makes in tightly set print: words it runs together
("ofJesus") and small capitals it takes for a small letter ("LoRD").

It decides from the shape of the text alone, so it only splits where hardly
any real word could be meant. (This module declares no TOOL, so the registry
skips it.)
"""
from __future__ import annotations

import re

import numpy as np

from pipeline.stages.ocr.word_boxes import white_columns

# A letter: \w without digits, also the raised ones of footnote numbers
_L = r"[^\W\d_²³¹⁰⁴-⁹]"

# The f of "of" and "if" hangs over the next letter and hides the space. Not
# split: the English words that begin that way (offer, office, often, iffy).
_AFTER_F = re.compile(
    r"^\W*(?:"
    r"[oO]f(?!f(?:$|\W|al\b|beat|cut|en|er|hand|ic|ing|ish|lin|load|peak|"
    r"print|put|road|s))(?!t(?:$|\W|en|times))"
    r"|[iI]f(?!f|s\b))"
    rf"(?={_L}|[“‘\"'(\[]\w)")

_SPLITS = [
    # end.The  world.”Jeremias  Two?”Reformed  (but not Ph.D. or p.m.)
    re.compile(r"[a-z)][.!?:][”’\"')\]]*(?=[“‘(\[]?[A-Z][a-z])"),
    # grace,which  all,”and
    re.compile(rf"(?:{_L}|\))[,;][”’]?(?=[“‘(\[]?{_L})"),
    # W.Torrance  J.V.Fesko  (but not D.Phil. or M.Div.)
    re.compile(r"\b[A-Z]\.(?=[A-Z][a-z]{2})"
               r"(?!(?:Phil|Min|Div|Miss|Litt|Mus|Res)\.)"),
    # StanleyJ. Grenz  (but not PhD.)
    re.compile(r"[a-z]{3}(?=[A-Z]\.$)"),
    # “many”is
    re.compile(rf"\w[”](?={_L})"),
    # the“many”
    re.compile(rf"{_L}(?=“\w)"),
]
# A straight quotation mark opens or closes; the one before it tells which
_STRAIGHT = re.compile(rf"[\w,;](\")(?={_L})")
_ADDRESS = re.compile(r"www\.|://|@", re.IGNORECASE)

_SMALL_CAPITALS = re.compile(r"\b(?:L[o0O]RD|G[o0]D)(?=\b|['’])")

_NARROW, _WIDE = set("fijlrtI.,;:'’‘\"“”!|()[]-"), set("mwMW")


def _cuts(text: str, quote_open: bool, english: bool) -> list[int]:
    """Where in *text* a space is missing."""
    if _ADDRESS.search(text):
        return []
    cuts = {m.end() for pattern in _SPLITS for m in pattern.finditer(text)}
    if english and (m := _AFTER_F.match(text)):
        cuts.add(m.end())
    for m in _STRAIGHT.finditer(text):
        before = text[:m.start(1)].count('"') % 2
        closes = quote_open != bool(before)
        cuts.add(m.end(1) if closes else m.start(1))
    return sorted(c for c in cuts if 0 < c < len(text))


def _quote_open_after(text: str, was_open: bool) -> bool:
    """Whether a quotation is still running at the end of this word."""
    for m in re.finditer(r"[“”\"]", text):
        if m[0] == '"':
            starts = not any(c.isalnum() for c in text[:m.start()])
            ends = not any(c.isalpha() for c in text[m.end():])
            # At one end of the word its place tells; inside it, it alternates
            was_open = starts if starts != ends else not was_open
        else:
            was_open = m[0] == "“"
    return was_open


def _width(text: str) -> float:
    """Rough printed width of *text*, in small letters."""
    return sum(0.55 if c in _NARROW else 1.5 if c in _WIDE
               else 1.3 if c.isupper() else 1.0 for c in text)


def _cut_box(word: dict, cuts: list[int], ink: np.ndarray) -> list[dict]:
    """The word in pieces, its box cut at the white gap nearest to where each
    space should be."""
    text, (x0, y0, x1, y1) = word["text"], word["bbox"]
    white = white_columns(ink, y0, y1)
    height, scale = y1 - y0, (x1 - x0) / _width(text)
    edges = [x0]
    for cut in cuts:
        guess = x0 + scale * _width(text[:cut])
        best, best_score = round(guess), 0.0
        start = max(0, edges[-1] + 1, round(guess - height / 2))
        stop = min(x1, len(white), round(guess + height / 2))
        x = start
        while x < stop:
            if not white[x]:
                x += 1
                continue
            end = x
            while end < stop and white[end]:
                end += 1
            middle = (x + end) / 2
            score = (end - x) - abs(middle - guess) / 4
            if score > best_score:
                best, best_score = round(middle), score
            x = end
        edges.append(min(max(best, edges[-1] + 1), max(x1, edges[-1] + 1)))
    edges.append(max(x1, edges[-1] + 1))
    ends = [0, *cuts, len(text)]
    return [{**word, "text": text[a:b], "bbox": (left, y0, right, y1)}
            for a, b, left, right in zip(ends, ends[1:], edges, edges[1:])]


def fix_words(lines: list[list[dict]], ink: np.ndarray) -> list[list[dict]]:
    """*lines* with the missing spaces and the small capitals put right."""
    # Other languages have words like "oferta"
    english = any(w["text"].lower() == "the" for line in lines for w in line)
    quote_open, out = False, []
    for line in lines:
        fixed = []
        for word in line:
            text = _SMALL_CAPITALS.sub(lambda m: m[0].upper().replace("0", "O"),
                                       word["text"])
            word = {**word, "text": text}
            cuts = _cuts(text, quote_open, english)
            fixed += _cut_box(word, cuts, ink) if cuts else [word]
            quote_open = _quote_open_after(text, quote_open)
        out.append(fixed)
    return out
