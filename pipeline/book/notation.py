"""Small letters and digits set low or high in a line of text, and when two
readings of a line are the same.

A lowered digit is written as itself (R₁) and lowered letters in braces
(PAP_{All}). The EPUB shows both as they are printed; where that can't be
done, plain() leaves the letters: PAPAll.
"""
from __future__ import annotations

import re
import unicodedata

_DIGITS = "0123456789"
_LOW, _HIGH = "₀₁₂₃₄₅₆₇₈₉", "⁰¹²³⁴⁵⁶⁷⁸⁹"
_TO_LOW, _TO_HIGH = str.maketrans(_DIGITS, _LOW), str.maketrans(_DIGITS, _HIGH)
_FROM_BOTH = str.maketrans(_LOW + _HIGH, _DIGITS * 2)
# Some lowered letters are signs of their own. Written in braces they are all
# alike
_LOW_LETTERS = {"\u2090": "a", "\u2091": "e", "\u2095": "h", "\u1d62": "i",
                "\u2c7c": "j", "\u2096": "k", "\u2097": "l", "\u2098": "m",
                "\u2099": "n", "\u2092": "o", "\u209a": "p", "\u1d63": "r",
                "\u209b": "s", "\u209c": "t", "\u1d64": "u", "\u1d65": "v",
                "\u2093": "x"}
_LOW_LETTER = re.compile(f"[{''.join(_LOW_LETTERS)}]+")
_LOWERED = re.compile(r"_\{([^{}\s]+)\}")
_RAISED = re.compile(r"\^\{([^{}\s]+)\}")


def _in_braces(text: str) -> str:
    return _LOW_LETTER.sub(lambda m: "_{" + "".join(
        map(_LOW_LETTERS.get, m[0])) + "}", text)


def plain(text: str) -> str:
    """Without the braces."""
    return _LOWERED.sub(r"\1", text)


def searchable(text: str) -> str:
    """As somebody would type it."""
    return plain(_in_braces(text)).translate(_FROM_BOTH)


def as_html(escaped: str) -> str:
    """*escaped* is text for HTML already."""
    return re.sub(f"[{_LOW}]+", lambda m: "<sub>" + m[0].translate(_FROM_BOTH)
                  + "</sub>",
                  _LOWERED.sub(r"<sub>\1</sub>", _in_braces(escaped)))


def tidy(text: str) -> str:
    """The notation of a model, which writes all digits in braces too."""
    def digits(table):
        return lambda m: m[1].translate(table) if m[1].isascii() \
            and m[1].isdigit() else m[0]
    text = _LOWERED.sub(digits(_TO_LOW), _in_braces(text))
    return _RAISED.sub(r"\1", _RAISED.sub(digits(_TO_HIGH), text))


# ── Two readings of one line ──────────────────────────────────────────────────

# Signs that stand for the same print. The proofreading leaves them as they are
_ALIKE = str.maketrans({
    **dict.fromkeys("“”„«»", '"'), **dict.fromkeys("‘’‚ʼ᾽´`", "'"),
    **dict.fromkeys("–—―‐‑−", "-"), "…": "...", "·": ".", "\u0387": ".",
    "∨": "V", "∣": "|"})


# A breathing before a Greek capital, as a sign of its own
_BEFORE_CAPITAL = re.compile("([\u1fbd\u1fbf\u1ffe'\u2019\u2018])([ΑΕΗΙΟΥΩΡ])")


def _bare(text: str) -> str:
    # Not yet the lowered letters: what stands in no braces can't tell them
    text = re.sub(r"(?<=[^\W_])_(?=[^\W_]|\{|\()", "",
                  _RAISED.sub(r"\1", _in_braces(text)))
    text = re.sub(r"[{}]", "", text).translate(_FROM_BOTH)
    text = _BEFORE_CAPITAL.sub(lambda m: m[2] + (
        "\u0314" if m[1] in "\u1ffe\u2018" else "\u0313"), text)
    text = unicodedata.normalize("NFC", text).translate(_ALIKE)
    text = re.sub(r"-+", "-", text.replace("''", '"'))
    # Spaces count between words, but not beside signs
    return re.sub(r"\s+(?=\W)|(?<=\W)\s+", "", " ".join(text.split()))


def _size_of_lowered(bare: str, marked: str) -> str:
    """*bare* with the lowered letters as large or small as *marked* has them.
    In print this small, IF and If are hard to tell apart."""
    for m in re.finditer(r"([^\W_]*)_\{(\w+)\}", marked):
        bare = re.sub(rf"(?<!\w){re.escape(m[1])}(?i:{re.escape(m[2])})(?!\w)",
                      m[1] + m[2], bare)
    return bare


def same_reading(one: str, other: str) -> bool:
    """Whether two readings say the same, but for quotation marks, the length
    of dashes, spaces beside signs, and how raised and lowered letters are
    written."""
    a, b = _bare(one), _bare(other)
    return a == b or _size_of_lowered(a, other) == _size_of_lowered(b, one)


def together(ours: str, second: str) -> str:
    """What two readings that are the same say: *ours*, with the lowered
    letters and the signs of logic where *second* has them."""
    def better(word):
        return as_html(word) != word or bool(set(word) & set("∨∧"))

    mine, others = ours.split(), second.split()
    if len(mine) != len(others) or not all(map(same_reading, mine, others)):
        return second if better(second) else ours
    return " ".join(b if better(b) else a for a, b in zip(mine, others))
