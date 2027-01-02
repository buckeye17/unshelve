"""Corrections to the recognised text, kept apart from it.

What the engine read stays in the page's ``*_ocr.json`` as it was. A
correction says how one printed line reads: ``read`` is the engine's reading
when the correction was made, ``text`` what the line says. Whoever wants the
page's text gets the corrections laid over it here, so they outlive processing
the page again: the new reading of the same line is corrected in the same
place, and where that can't be done with certainty the correction is reported
as doubtful instead (store.issues then asks the user).
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import NamedTuple

# How alike two readings of one printed line are at least, from 0 to 1, and
# how much less alike the next best line must be
_SAME_LINE = 0.7
_CLEARLY = 0.1
# Pieces of one line are about as high as each other
_AS_HIGH = 0.6
_SAME_PRINT = 0.75
# How much of its height a line shares with one in another column
_SAME_HEIGHT = 0.3
# A line the user has settled is taken for the same in a new reading that
# differs from it by no more than this
_SAME_TEXT = 0.9

# Most letters that a character-level fix changes in one place
_SMALL_FIX = 2


class PageText(NamedTuple):
    """A page's text with its corrections."""
    ocr: dict                   # as the exporters want it, corrected
    raw: list[str]              # the printed lines as the engine read them
    lines: list[str]            # the same lines, corrected
    boxes: list[tuple]          # left, top, right, bottom of each
    used: dict[int, dict]       # line -> the correction that applies to it
    doubtful: list[tuple[dict, int | None]]     # (correction, its line if known)


def page_text(ocr: dict, corrections: list[dict] | None) -> PageText | None:
    """None when the engine gives no printed lines (Docling): nothing can be
    corrected there."""
    if ocr.get("words") is None:
        return None
    printed = printed_lines(ocr["words"])
    sep = _separator(ocr, printed)
    raw = [sep.join(w["text"] for w in line) for line in printed]
    boxes = [_box(line) for line in printed]
    used, doubtful = _place_all(raw, corrections or [])
    lines = [used[i][1] if i in used else text for i, text in enumerate(raw)]
    if lines != raw:
        ocr = _with_lines(ocr, printed, lines, sep)
    return PageText(ocr, raw, lines, boxes,
                    {i: correction for i, (correction, _) in used.items()},
                    doubtful)


def corrected(ocr: dict | None, corrections: list[dict] | None) -> dict | None:
    """*ocr* with the corrections that can be placed."""
    if not ocr or not corrections:
        return ocr
    page = page_text(ocr, corrections)
    return page.ocr if page else ocr


def is_small_fix(before: str, after: str) -> bool:
    """Whether only characters change, a letter or two at a place, or the
    spaces between words. Words that come or go are more than that."""
    old, new = before.split(), after.split()
    pairs: list[tuple[str, str]] = []
    for _, i1, i2, j1, j2 in _changes(old, new):
        # Word by word, or together where words were joined or split
        pairs += zip(old[i1:i2], new[j1:j2]) if i2 - i1 == j2 - j1 \
            else [("".join(old[i1:i2]), "".join(new[j1:j2]))]
    return all(_distance(was, becomes) <= _SMALL_FIX
               and bool(re.search(r"\w", was)) == bool(re.search(r"\w", becomes))
               for was, becomes in pairs)


_RAISED = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789")
_QUOTES = str.maketrans("\u201c\u201d\u201e\u2018\u2019", "\"\"\"''")
# What raised numbers are mostly misread as, at the end of a word
_MARK_LIKE = re.compile(r"[\u00aa\u00ba\u00ae\u00b0\u00b9\u00b2\u00b3\u00ab\u00bb]+(?=\s|$)")


def note_numbers_added(before: str, after: str) -> list[tuple[str, bool]]:
    """The numbers of footnotes that *after* may have more than *before*, when
    nothing else changes but a letter or two at a place: each as (number,
    whether it begins the line, as before the footnote itself)."""
    before = _MARK_LIKE.sub("", before.translate(_QUOTES))
    after = after.translate(_QUOTES)
    found = []
    start = re.match(r"(\d{1,3}) ?(?=[^\W\d_]|[\"'])", after.translate(_RAISED))
    if start and is_small_fix(before, after[start.end():]):
        found.append((start[1], True))
    words = after.split()
    for k, word in enumerate(words):
        end = re.fullmatch(r"(.*[^\W\d_]\D*)(\d{1,3})", word) \
            or re.fullmatch(r"(.+?)([\u2070\u00b9\u00b2\u00b3\u2074-\u2079]{1,3})", word)
        if end and is_small_fix(
                before, " ".join([*words[:k], end[1], *words[k + 1:]])):
            found.append((end[2].translate(_RAISED), False))
    return found


def find_line(raw: list[str], read: str, text: str | None,
              line: int | None) -> int | None:
    """Which of the lines *raw* is the one that was read as *read* and says
    *text*; None when it isn't clear. *line* is where it was before."""
    texts = {read, text} if text is not None else {read}
    exact = [i for i, r in enumerate(raw) if r == read] \
        or [i for i, r in enumerate(raw) if r in texts]
    if exact:
        return min(exact, key=lambda i: abs(i - (line or 0)))
    likeness = sorted(((max(_ratio(r, t) for t in texts), i)
                       for i, r in enumerate(raw)), reverse=True)
    if not likeness or likeness[0][0] < _SAME_LINE or (
            len(likeness) > 1
            and likeness[0][0] - likeness[1][0] < _CLEARLY):
        return None
    return likeness[0][1]


def has_line_like(raw: list[str], read: str) -> bool:
    """Whether one of the lines *raw* may be the one that was read as *read*."""
    return any(_ratio(r, read) >= _SAME_LINE for r in raw)


def beside(boxes: list[tuple], at: int) -> list[int]:
    """The lines at the height of this one, in other columns of the page,
    from left to right."""
    left, top, right, bottom = boxes[at]
    return sorted((i for i, (l, t, r, b) in enumerate(boxes)
                   if (l >= right or r <= left)
                   and min(b, bottom) - max(t, top)
                   > _SAME_HEIGHT * min(b - t, bottom - top)),
                  key=lambda i: boxes[i][0])


def same_print(boxes: list[tuple], at: int) -> list[int]:
    """The other lines that lie over this one: pieces of one printed line that
    was read as several. An initial or a raised number is not as high, and
    the next line of a slanted page shares less of the height."""
    left, top, right, bottom = boxes[at]
    found = []
    for i, (l, t, r, b) in enumerate(boxes):
        low, high = sorted((b - t, bottom - top))
        if i != at and low > _AS_HIGH * high and r > left and l < right \
                and min(b, bottom) - max(t, top) > _SAME_PRINT * low:
            found.append(i)
    return found


def covers(text: str, piece: str) -> bool:
    """Whether *text* says what *piece* says too, save for a letter or two."""
    whole, part = (re.sub(r"[\W_]", "", s).casefold() for s in (text, piece))
    return bool(part) and (part in whole or sum(
        m.size for m in _matcher(whole, part).get_matching_blocks()
        if m.size > 1) >= 0.8 * len(part))


def is_read_apart(text: str, lines: list[str], boxes: list[tuple]) -> bool:
    """Whether *text* is what several of the *lines* say that are beside each
    other. Columns are sometimes read as one line, and apart when the page is
    processed again."""
    plain = ["".join(line.split()) for line in lines]

    def follows(rest: str, at: int) -> bool:
        return not rest or any(
            follows(rest[len(plain[i]):], i) for i in beside(boxes, at)
            if boxes[i][0] >= boxes[at][2] and plain[i]
            and rest.startswith(plain[i]))
    whole = "".join(text.split())
    return any(line and line != whole and whole.startswith(line)
               and follows(whole[len(line):], i)
               for i, line in enumerate(plain))


def lines_within(text: str, lines: list[str], most: int = 5) -> list[int]:
    """The lines that hold a part of *text*, or the one that is most like it:
    what may have become of a line that is read differently."""
    whole = "".join(text.split())
    parts = [i for i, line in enumerate(lines)
             if len(plain := "".join(line.split())) > 2 and plain in whole]
    if parts or not lines:
        return parts[:most]
    best = max(range(len(lines)), key=lambda i: _ratio(lines[i], text))
    return [best] if _ratio(lines[best], text) >= 0.5 else []


# ── Placing ───────────────────────────────────────────────────────────────────

def _place_all(raw: list[str], corrections: list[dict]):
    """({line: (correction, corrected text)}, doubtful). Readings that did not
    change find their line first, so that a similar one can't take it."""
    used: dict[int, tuple[dict, str]] = {}
    doubtful = []
    exact = {c["read"] for c in corrections} & set(raw)
    for correction in sorted(corrections, key=lambda c: c["read"] not in exact):
        free = [i for i in range(len(raw)) if i not in used]
        found = find_line([raw[i] for i in free], correction["read"],
                          correction["text"],
                          sum(i < (correction.get("line") or 0) for i in free))
        place = None if found is None else free[found]
        text = None if place is None else _reading(raw[place], correction)
        if text is None:
            doubtful.append((correction, place))
        else:
            used[place] = (correction, text)
    return used, doubtful


def _reading(now: str, correction: dict) -> str | None:
    """What the line says that is now read as *now*; None when in doubt."""
    read, text = correction["read"], correction["text"]
    if now == read or now == text:
        return text
    if correction.get("by_user"):
        # The user has settled the whole line, so whatever else differs is a
        # slip of the engine, unless there is more or less of it now
        same = max(_ratio(now, read), _ratio(now, text)) >= _SAME_TEXT \
            and len(now.split()) in (len(read.split()), len(text.split()))
        return text if same else None
    merged = _merge(read.split(), text.split(), now.split())
    if merged is None and _ratio(read, text) < _SAME_LINE \
            and _ratio(now, text) >= _SAME_TEXT:
        # It was jumbled and typed from the print, and is read well by now
        return text
    return merged


def _merge(read: list[str], text: list[str], now: list[str]) -> str | None:
    """The changes from *read* to *text*, made in *now*, another reading of
    the same line. None when something else stands there than the words to
    change, more than a letter or two from what they should be."""
    kept: dict[int, int] = {}       # word of read -> the same word of now
    for op, i1, i2, j1, _ in _matcher(read, now).get_opcodes():
        if op == "equal":
            kept.update((i1 + k, j1 + k) for k in range(i2 - i1))
    settled = {j for op, _, _, j1, j2 in _matcher(now, text).get_opcodes()
               if op == "equal" for j in range(j1, j2)}
    out = list(now)
    for op, i1, i2, j1, j2 in reversed(_changes(read, text)):
        if j2 > j1 and all(j in settled for j in range(j1, j2)):
            continue    # read correctly by now
        before = -1 if i1 == 0 else kept.get(i1 - 1)
        after = len(now) if i2 == len(read) else kept.get(i2)
        together = None not in (before, after) and after == before + 1
        if i1 == i2:    # words to put in, between two that are still there
            if not together:
                return None
            out[after:after] = text[j1:j2]
            continue
        if j1 == j2 and together:
            continue    # the words to take out are gone by now
        places = [kept.get(i) for i in range(i1, i2)]
        if None not in places and places[-1] - places[0] == i2 - i1 - 1:
            start, end = places[0], places[-1] + 1
        elif None not in (before, after) and is_small_fix(
                " ".join(now[before + 1:after]), " ".join(text[j1:j2])):
            start, end = before + 1, after      # misread in yet another way
        else:
            return None
        out[start:end] = text[j1:j2]
    return " ".join(out)


# ── The corrected page ────────────────────────────────────────────────────────

def printed_lines(words: list[dict]) -> list[list[dict]]:
    lines: dict[int, list[dict]] = {}
    for word in words:
        lines.setdefault(word["line"], []).append(word)
    return list(lines.values())


def _separator(ocr: dict, printed: list[list[dict]]) -> str:
    """What the engine's text has between two words: nothing for scripts
    written without spaces."""
    return next((sep for sep in (" ", "")
                 if _lines_per_block(ocr, printed, sep) is not None), " ")


def _lines_per_block(ocr: dict, printed: list[list[dict]],
                     sep: str) -> list[int] | None:
    """How many printed lines each paragraph takes up, told from its text.
    None when the paragraphs were not made from these lines."""
    from pipeline.stages.ocr.text_layout import join_lines
    counts, start = [], 0
    for block in ocr.get("blocks") or []:
        end = start + 1
        while end <= len(printed) \
                and join_lines(printed[start:end], sep) != block["text"]:
            end += 1
        if end > len(printed):
            return None
        counts.append(end - start)
        start = end
    return counts if start == len(printed) else None


def _with_lines(ocr: dict, printed: list[list[dict]], lines: list[str],
                sep: str) -> dict:
    """*ocr* with its printed lines saying *lines*: words, paragraphs and the
    whole text."""
    from pipeline.stages.ocr.text_layout import layout_text, make_block
    new = [_reword(words, text, sep) for words, text in zip(printed, lines)]
    counts = _lines_per_block(ocr, printed, sep)
    words = [word for line in new for word in line]
    if counts is None:
        full_text, blocks, words = layout_text(
            words, bool((ocr.get("params") or {}).get("paragraph", True)), sep)
        return {**ocr, "full_text": full_text, "blocks": blocks, "words": words}
    blocks, start = [], 0
    for old, count in zip(ocr["blocks"], counts):
        group = [line for line in new[start:start + count] if line]
        start += count
        if group:
            blocks.append({**make_block(group, len(blocks), sep),
                           "block_type": old.get("block_type", "paragraph")})
    old_texts = [block["text"] for block in ocr["blocks"]]
    joiner = "\n" if len(old_texts) > 1 \
        and "\n".join(old_texts) == ocr["full_text"] else "\n\n"
    return {**ocr, "words": words, "blocks": blocks,
            "full_text": joiner.join(b["text"] for b in blocks)}


def _reword(words: list[dict], text: str, sep: str) -> list[dict]:
    """The line's words so that they say *text*. Words that stay keep their
    boxes; new ones share the place of those they replace."""
    old = [w["text"] for w in words]
    if sep.join(old) == text:
        return words
    new, line = text.split(), words[0]["line"]
    out: list[dict] = []
    for op, i1, i2, j1, j2 in _matcher(old, new).get_opcodes():
        if op == "equal":
            out += words[i1:i2]
        elif op == "replace" and i2 - i1 == j2 - j1:
            out += [{**w, "text": t} for w, t in zip(words[i1:i2], new[j1:j2])]
        elif op == "replace":
            out += _spread(new[j1:j2], _box(words[i1:i2]), line)
        elif op == "insert":
            # In the room between its neighbours, which there may be none of:
            # then together with the word before (or after)
            if out:
                last = out.pop()
                left, top, right, bottom = last["bbox"]
                if i1 < len(words):
                    right = max(right, words[i1]["bbox"][0])
                out += _spread([last["text"], *new[j1:j2]],
                               (left, top, right, bottom), line)
            else:
                first = words[0]
                parts = _spread([*new[j1:j2], first["text"]], first["bbox"],
                                line)
                out += parts[:-1]
                words = [parts[-1], *words[1:]]
    return out


def _spread(texts: list[str], box, line: int) -> list[dict]:
    """*texts* side by side in *box*, each as wide as it is long."""
    left, top, right, bottom = box
    total = sum(len(t) + 1 for t in texts) - 1
    out, at = [], 0
    for text in texts:
        x0 = left + (right - left) * at / total
        x1 = left + (right - left) * (at + len(text)) / total
        out.append({"bbox": (round(x0), top, round(x1), bottom), "text": text,
                    "line": line})
        at += len(text) + 1
    return out


def _box(words: list[dict]) -> tuple:
    boxes = [w["bbox"] for w in words]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


# ── Comparing ─────────────────────────────────────────────────────────────────

def _matcher(a, b) -> SequenceMatcher:
    return SequenceMatcher(None, a, b, autojunk=False)


def _changes(a: list[str], b: list[str]) -> list[tuple]:
    return [op for op in _matcher(a, b).get_opcodes() if op[0] != "equal"]


def word_changes(before: str, after: str) -> tuple[list, list]:
    """Both lines as [(words, whether they differ from the other line), ...],
    to show what a correction changes."""
    old, new = before.split(), after.split()
    ops = _matcher(old, new).get_opcodes()
    return ([(" ".join(old[i1:i2]), op != "equal")
             for op, i1, i2, _, _ in ops if i2 > i1],
            [(" ".join(new[j1:j2]), op != "equal")
             for op, _, _, j1, j2 in ops if j2 > j1])


def _ratio(a: str, b: str) -> float:
    return _matcher(a, b).ratio()


def _distance(a: str, b: str) -> int:
    """Fewest letters to replace, add or drop to get from *a* to *b*."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1,
                                           previous + (x != y))
    return row[-1]
