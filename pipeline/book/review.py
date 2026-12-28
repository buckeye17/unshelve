"""Which pages want a human look, and why.

The signals come from the stages and the passes over the whole book; this
module only turns them into the reasons shown on the page cards, so the page
strip, its Review filter and the Next/Prev buttons all agree.
"""
from __future__ import annotations

import statistics

# A blank verdict below this confidence means the classifier was not sure
# either way (0.7: ambiguous sharpness band, 0.6: no detector available) —
# worth a human look even when the verdict was "content".
_BLANK_CONFIDENT = 0.9

# At or below this the crop itself is in doubt: most of the ink was dropped
# (usually a cover), or a region was kept that may be a hand.
_CROP_DOUBTFUL = 0.45

# Fewest ink pixels on one side of the crop box, going on beyond it, that count
# as print cut off (see tight_text_crop, which reports them as "cut_ink").
_CUT_INK_PX = 3

# Every page is brought onto the book's page size. One that still differs by
# more than this did not fit on it: the crop took in a hand, the scanner bed
# or part of the facing page.
_SIZE_TOLERANCE = 0.03
# Fewest pages that make a usual size.
_MIN_PAGES = 6


# Reasons that are about the crop. Accepting one means that this crop is fine,
# not whatever the page is cropped to later.
_ABOUT_THE_CROP = {"check crop", "unusual size", "ink on the crop edge",
                   "check your crop"}
# A page has changed enough to ask again when it is turned by this many degrees
# more or less, or an edge of the crop has moved by this part of the page
_TURNED = 0.5
_MOVED = 0.01


def is_cover(page: dict) -> bool:
    crop = (page.get("transforms") or {}).get("crop") or {}
    return crop.get("enabled", True) \
        and bool((crop.get("params") or {}).get("cover"))


def is_processed(page: dict) -> bool:
    return any((page.get("transforms") or {}).values())


def _failed_stages(page: dict) -> list[str]:
    """Stages that broke off with an error (see pipeline.runner)."""
    return [stage for stage, entry in (page.get("transforms") or {}).items()
            if (entry or {}).get("failed")]


def _final_size(page: dict) -> tuple[int, int] | None:
    scale = (page.get("transforms") or {}).get("scale") or {}
    params = scale.get("params") or {}
    w, h = params.get("target_width_px"), params.get("target_height_px")
    return (int(w), int(h)) if w and h else None


def shape(page: dict) -> dict:
    """How the page is turned and cropped (store.project.Shape)."""
    def params(stage: str) -> dict:
        entry = (page.get("transforms") or {}).get(stage) or {}
        return (entry.get("params") or {}) if entry.get("enabled", True) else {}
    return {"turned": float(params("orientation").get("rotation_degrees") or 0)
            + float(params("deskew").get("skew_angle_degrees") or 0),
            "crop_box": params("crop").get("crop_box")}


def _turned(then: dict, now: dict) -> bool:
    return abs(then["turned"] - now["turned"]) > _TURNED


def _has_changed(then: dict | None, page: dict) -> bool:
    """Whether the page came out differently since the user looked at it as
    *then*, so that what was decided is in doubt. Not known: no."""
    if not then:
        return False
    now = shape(page)
    before, box = then.get("crop_box"), now["crop_box"]
    if _turned(then, now) or bool(before) != bool(box):
        return True
    return bool(box) and any(abs(a - b) > _MOVED * max(box)
                             for a, b in zip(before, box))


def book_facts(pages: list[dict], issues: list[dict] | None = None) -> dict:
    """What review_reasons needs to know about the rest of the book: the
    usual finished size (None in a very short book), each page's place,
    whether the book has been processed (most of its pages have), and which
    pages have raised *issues* that are not settled."""
    raised: dict[str, list[str]] = {}
    for issue in issues or []:
        if issue["state"] != "settled":
            raised.setdefault(issue["page"], []).append(issue["kind"])
    pages_in = [page for page in pages if not page.get("left_out")]
    sizes = [size for page in pages_in
             if not page.get("is_blank") and not is_cover(page)
             and (size := _final_size(page))]
    usual = None
    if len(sizes) >= _MIN_PAGES:
        usual = tuple(statistics.median(s[k] for s in sizes) for k in (0, 1))
    processed = sum(map(is_processed, pages_in))
    return {"size": usual, "processed": processed > 0.5 * len(pages_in),
            "raised": raised,
            "place": {page.get("index"): i for i, page in enumerate(pages)}}


def all_reasons(page: dict, facts: dict | None = None) -> list[str]:
    """Every reason to look at this page, accepted by the user or not.

    Processing: the page was left out when the rest of the book was
    processed (its scan cannot be read, or the run was stopped), or one of
    its steps failed.

    Crop: the crop stage was not confident, or the page came out at another
    size than the rest of the book, and nobody set the crop by hand. Or its
    edge runs through ink, which may be letters cut off. A crop set by hand
    is in doubt when the page has been turned differently since.

    Blankness: a blank suggestion awaiting acceptance, or an uncertain
    blank verdict.

    Order: page-number tracking exists to prove the scans are complete,
    unique and in order, so a page is flagged whenever that arithmetic
    could not confirm its position — "suspect" (the number sequence
    breaks around it: a missing, duplicated or misordered scan, or a
    stubborn misread) and "unknown" (nothing to verify against) both
    mean unconfirmed order. "verified" and "inferred" both prove it.
    A page scanned twice names its other copy, on both of them.
    No entry at all means the book pass has not run, which flags
    nothing.

    A page that is left out of the book needs none of this."""
    if page.get("left_out"):
        return []
    facts = facts or {}
    reasons = []
    is_blank = page.get("is_blank", False)
    if not is_blank and facts.get("processed") and not is_processed(page):
        return ["not processed"]
    reasons += [f"{stage} failed" for stage in _failed_stages(page)
                if not is_blank]
    crop = (page.get("transforms") or {}).get("crop") or {}
    if not is_blank and not crop.get("manual_override") and not is_cover(page):
        confidence = crop.get("confidence")
        size, usual = _final_size(page), facts.get("size")
        # The crop took the page for blank, and it was cleaned to white, but
        # the check on the scan itself found something on it
        disputed = (crop.get("params") or {}).get("blank") \
            and page.get("detected_blank") is False
        if disputed or (confidence is not None
                        and confidence <= _CROP_DOUBTFUL):
            reasons.append("check crop")
        elif size and usual and any(abs(a - b) > _SIZE_TOLERANCE * b
                                    for a, b in zip(size, usual)):
            reasons.append("unusual size")
        if ((crop.get("params") or {}).get("cut_ink") or 0) >= _CUT_INK_PX:
            reasons.append("ink on the crop edge")
    elif not is_blank and crop.get("manual_override") \
            and not crop.get("from_settings") and page.get("cropped_as") \
            and _turned(page["cropped_as"], shape(page)):
        reasons.append("check your crop")
    if not is_blank:
        conf = page.get("blank_confidence")
        if page.get("detected_blank"):
            reasons.append("possible blank")
        elif (page.get("detected_blank") is False
              and conf is not None and conf < _BLANK_CONFIDENT):
            reasons.append("uncertain blank")
    if is_cover(page):
        return reasons      # carries no page number
    number = page.get("page_number") or {}
    other = (facts.get("place") or {}).get(number.get("duplicate_of"))
    if other is not None:
        reasons.append(f"duplicate scan (p.{other + 1})")
    elif number.get("status") == "suspect":
        reasons.append("breaks page order")
    elif number.get("status") == "unknown":
        reasons.append("order unconfirmed")
    return reasons


def open_reasons(page: dict, facts: dict | None = None) -> list[str]:
    """The reasons to look at this page that the user has not marked as
    reviewed, or not for the page as it is now."""
    accepted = set(page.get("reviewed") or [])
    if accepted & _ABOUT_THE_CROP and _has_changed(page.get("reviewed_as"), page):
        accepted -= _ABOUT_THE_CROP
    return [r for r in all_reasons(page, facts) if r not in accepted]


def review_reasons(page: dict, facts: dict | None = None) -> list[str]:
    """Why this page still wants a human look (empty = it doesn't): the open
    reasons, and the issues somebody raised about it. These put the warning
    dot on the card, which shows them verbatim."""
    raised = ((facts or {}).get("raised") or {}).get(page.get("filename"), [])
    return [f"issue: {kind}" for kind in raised] + open_reasons(page, facts)
