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
_LOWERED = re.compile(r"_\{([^{}\s]+)\}")
_RAISED = re.compile(r"\^\{([^{}\s]+)\}")


def plain(text: str) -> str:
    """Without the braces."""
    return _LOWERED.sub(r"\1", text)


def searchable(text: str) -> str:
    """As somebody would type it."""
    return plain(text).translate(_FROM_BOTH)


def as_html(escaped: str) -> str:
    """*escaped* is text for HTML already."""
    return re.sub(f"[{_LOW}]+", lambda m: "<sub>" + m[0].translate(_FROM_BOTH)
                  + "</sub>", _LOWERED.sub(r"<sub>\1</sub>", escaped))


def tidy(text: str) -> str:
    """The notation of a model, which writes all digits in braces too."""
    def digits(table):
        return lambda m: m[1].translate(table) if m[1].isascii() \
            and m[1].isdigit() else m[0]
    text = _LOWERED.sub(digits(_TO_LOW), text)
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
    text = re.sub(r"(?<=[^\W_])_(?=[^\W_]|\{|\()", "", _RAISED.sub(r"\1", text))
    text = re.sub(r"[{}]", "", text).translate(_FROM_BOTH)
    text = _BEFORE_CAPITAL.sub(lambda m: m[2] + (
        "\u0314" if m[1] in "\u1ffe\u2018" else "\u0313"), text)
    text = unicodedata.normalize("NFC", text).translate(_ALIKE)
    text = re.sub(r"-+", "-", text.replace("''", '"'))
    # Spaces count between words, but not beside signs
    return re.sub(r"\s+(?=\W)|(?<=\W)\s+", "", " ".join(text.split()))


def same_reading(one: str, other: str) -> bool:
    """Whether two readings say the same, but for quotation marks, the length
    of dashes, spaces beside signs, and how raised and lowered letters are
    written."""
    return _bare(one) == _bare(other)


def together(ours: str, second: str) -> str:
    """What two readings that are the same say: *ours*, with the lowered
    letters where *second* has them."""
    mine, others = ours.split(), second.split()
    if len(mine) != len(others) or not all(map(same_reading, mine, others)):
        return second if as_html(second) != second else ours
    return " ".join(b if as_html(b) != b else a for a, b in zip(mine, others))
