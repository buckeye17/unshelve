"""Crop pixel-tight to the printed text/content.

Groups ink into text lines, filters out scanner artefacts (border shadows,
thin edge lines, isolated stray marks), then measures the crop box on the
actual ink pixels of what remains — no dilation slop. Designed for the
margin-normalisation workflow: crop dead tight here, re-introduce uniform
margins at export.

Anything connected to the scan border through non-paper pixels — the
scanner bed and the hand holding the page — is removed before component
analysis and painted over with paper colour in the cropped output.
"""
from __future__ import annotations
import numpy as np
import cv2

from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "margin_px",
        "type": "slider",
        "label": "Margin around content (px)",
        "min": 0, "max": 60, "step": 2, "default": 0,
        "about": "Paper to leave around the print, in pixels of the "
                 "scan. A few keep pale or worn letters at the edge from "
                 "being shaved.",
    },
    {
        "name": "min_blob_area_px",
        "type": "slider",
        "label": "Ignore blobs smaller than (px²)",
        "min": 10, "max": 500, "step": 10, "default": 80,
        "about": "Specks smaller than this are no print. Raise it for "
                 "dirty paper, lower it for print so small or pale that "
                 "it falls apart.",
    },
]

RESULT_SCHEMA: list[dict] = [
    {
        "name": "crop_box",
        "type": "box",
        "label": "Crop box (px)",
        "components": ["Left", "Top", "Right", "Bottom"],
    },
    {
        "name": "page_box",
        "type": "box",
        "label": "Paper box (px)",
        "components": ["Left", "Top", "Right", "Bottom"],
    },
]

# A component may be dropped as a stray mark if it holds under 1% of the ink,
# sits more than 3% of the image dimension away from the rest, AND lies
# outside the rest's span on the perpendicular axis. The last condition keeps
# page furniture: a page number below the body text is centred within the
# text column and must survive, while a pen slash in the corner must not.
_STRAY_INK_SHARE = 0.01
_STRAY_GAP_RATIO = 0.03
_STRAY_SPAN_SLACK = 0.02


# Paper-edge detection: walking outward from the text box, a row/column ends
# the paper when at least this fraction of its pixels (within the text box's
# perpendicular span) is darker than the paper by the given delta, sustained
# for a couple of consecutive rows/columns. Scanner-bed background, page-edge
# shadows, and the dark rule beside a facing page all qualify; plain paper
# (including a bright facing page beyond the edge line) does not.
_PAGE_EDGE_DARK_DELTA = 50
_PAGE_EDGE_DARK_FRAC = 0.55
_PAGE_EDGE_STRONG_FRAC = 0.85
_PAGE_EDGE_RUN = 2

# A physical book page is taller than it is wide. A detected paper box wider
# than this fraction of its height means an edge was missed (e.g. the crease
# between two flush pages leaves no dark line), so the wider side falls back
# to mirroring the opposite margin.
_MAX_PAGE_ASPECT = 0.85

# Blank-page detection. Printed ink is far darker than paper (~170+ grey
# levels on the sample library), while the show-through and edge shadows
# that survive filtering on a blank page are not (~50-60). Show-through can
# occasionally beat that delta on thin paper, but it is always *blurred* by
# the paper, so a content box whose interior holds almost no sharp-gradient
# pixels is show-through, not print. A tiny box whose interior is mostly far
# darker than paper (a sliver inside the scanner-bed band) is equally
# implausible as content. Only a scan that is mostly paper-bright can be
# blank at all: covers (light text on dark art, where no dark-ink box
# exists either) must never take this path, since the paper-edge walk has
# no paper to find on them.
_MIN_INK_DELTA = 90
_MIN_BOX_SHARP = 0.01   # sharp-pixel fraction inside the content box
_BLANK_CONFIDENCE = 0.5
_BLANK_BRIGHT_LEVEL = 170
_BLANK_BRIGHT_FRAC = 0.6
# None of that holds against rows of letters, though. A page that ends after a
# few lines has all its text near the top edge and is mostly empty paper, so
# it can fail each test above. Letter-like marks standing in rows (see
# covered_print_marks) settle it: none on any labelled blank page, 10 on the
# sparsest page measured, a half title of four words.
_PRINT_ROW_MARKS = 8
_PRINT_ROW_CONTRAST = 100
# A content box confined entirely to this outer fraction of the scan on one
# side is a page-stack edge or holding finger, never a text block (real
# content starts near the margin but extends inward).
_BORDER_BAND_FRAC = 0.15

# A single component confined to the border band whose ink is clearly
# lighter than print is a holding finger's edge, a page-stack shadow, or
# gutter junk — never text. Real print measures a ≥ ~157 grey-level delta
# to paper on the sample library (a page number included); finger edges
# measure ≤ ~150. The margin keeps genuinely dark page furniture safe.
_BAND_JUNK_DELTA = 155
# A hand holding the page reaches past the border band, as blobs that sit
# entirely beside the text column. The column is anchored on the line-like
# components (at least this fraction of the widest blob — body lines, a
# figure); anything wholly outside its x-span plus the slack is junk,
# however dark (crease shadows between fingers measure like ink). Page
# furniture is safe: numbers and running heads sit within the column.
# The ink-share cap keeps the rule from ever gutting an unusual layout.
# (Some books set the page number in the outer margin instead, wholly
# outside the column: see _FURNITURE_* below.)
_COLUMN_MIN_WIDTH_FRAC = 0.45
_COLUMN_SLACK_FRAC = 0.02
_COLUMN_JUNK_MAX_SHARE = 0.15

# Print, as opposed to a finger edge or shadow, whatever the page-wide paper
# estimate says. The two rules above compare a blob's median pixel with the
# whole page's paper level, which misjudges thin small-cap headers and text
# on shaded paper: real lines measure down to ~120 that way. Against the
# paper right around it, the dark part of a blob separates cleanly on the
# sample library: print >= ~149, finger edges <= ~95. What else passes that
# contrast is told apart by shape: page-edge slivers are far narrower than a
# digit, and speckle arcs and fingernail rims are a single sparse stroke.
_PRINT_LOCAL_DELTA = 135
# A blurred page number measures a little less, and so does dirt along the edge
# of the paper. The number stands beside the first or last printed line; there
# this is enough. Only there are pieces of marks put together, too (_HALVES_*).
_PRINT_BESIDE_DELTA = 125
_PRINT_BESIDE_MIN_WIDTH = 3.0       # of that line, in median line heights
_PRINT_HEIGHT_RANGE = (0.3, 2.0)    # of the median text-line height
_PRINT_MIN_WIDTH = 0.3              # of the median text-line height
_PRINT_MIN_FILL = 0.2               # ink share of a single-stroke blob's box

# A page number in the outer margin: a print blob beside the column, no
# wider than a few digits, close to the column and level with (or outside)
# the first or last line. Hands and edge marks beside the body fail this.
_FURNITURE_MAX_WIDTH = 4.0          # of the median text-line height
_FURNITURE_MAX_GAP_FRAC = 0.12      # of the scan width
_FURNITURE_LEVEL_SLACK = 1.0        # of the median text-line height

# A small digit can come apart where its stroke is thinnest: a "2" into its bow
# and its foot, each too low to pass for print. Two narrow pieces, one right
# above the other and together no higher than a line, are one mark.
_HALVES_MIN_OVERLAP = 0.6           # of the narrower one's width
_HALVES_MAX_GAP = 0.25              # of the median text-line height
_HALVES_MAX_HEIGHT = 1.2            # likewise, of both together

# A column of numbers beside the text, as on a contents page: it is part of the
# text, for the crop and for the margins. No other rule can tell: the numbers
# stand apart from the text like a hand's pieces do, and only the first and the
# last are where a page number could be. What marks them is that several narrow
# print blobs line up, each level with a line of the text.
_NUMBERS_MIN = 3
_NUMBERS_ALIGN = 1.0                # of the median text-line height
_NUMBERS_MAX_GAP_FRAC = 0.25        # of the scan width, to the text

# Whole letters. The box is measured on thresholded ink, which leaves out the
# soft edge of the letters, the dots on some i's, and what was dropped as lying
# beside the text although the box cuts through it. A piece that crosses the
# box and is print pulls the box out to its end. A piece is anything darker
# than the paper around it by _EDGE_SOFT_DELTA, with ink (_EDGE_INK_DELTA) in
# it. One that reaches further out than a line of text is high, or to the edge
# of the scan, is a finger, a picture or the paper's edge, and the box stays
# where it is. One without any of the text's own ink in it is dust, unless it is
# above or below the text and as close to it as a dot is to its i, or one of
# several of a letter's size along that side: a line in grey print.
_EDGE_INK_DELTA = 90
_EDGE_SOFT_DELTA = 45
_EDGE_DOT_REACH = 0.4               # of the median text-line height
_EDGE_DOT_SIZE = 0.3                # likewise
_EDGE_DOT_GAP = 0.15                # likewise
_EDGE_ROW = 4
_EDGE_LETTER_RANGE = (0.4, 3.0)     # of the median text-line height
_EDGE_STROKE_MIN = 0.25             # likewise: grey letters come in pieces
_EDGE_MAX_LINE = 0.02               # of the scan height; a title is no measure
# The page goes to Review when this many pixels of ink still lie on one side
# of the box and go on beyond it, in pieces larger than a speck. Strokes too
# faint for ink count when there are several (_EDGE_ROW): grey print.
_EDGE_CUT_PX = 3
# A printed rule (this many times longer than high, its line no thicker than a
# hairline) with at least this share of its length inside the box is kept
# whole. One that is short against the text must end close to it: the edge of a
# sticker looks the same.
_RULE_MIN_ASPECT = 15
_RULE_MIN_INSIDE = 0.5
_RULE_MIN_WIDTH = 0.8               # of the box

# Large grey print above or below the text: the number of a chapter, "Part I".
# The threshold for ink sees strokes that are darker than what is right around
# them, and in letters this large only finds scraps of their outline. They are
# looked for by their tone instead: evenly grey, and with an edge as sharp for
# their depth as that of black print. What shows through from the other side,
# skin and the shadow of the paper's edge are blurred (_GREY_MIN_SHARP).
_GREY_REACH_FRAC = 0.12             # of the scan height, from the text
_GREY_SOFT_DELTA = 14               # darker than the paper around it
_GREY_DEPTH_RANGE = (22, 100)       # the median of the letter
_GREY_MAX_SPREAD = 10               # standard deviation within the letter
_GREY_MIN_SHARP = 0.22              # steepest slope of the edge / depth
_GREY_MAX_WARM = 30                 # R-B against the paper's
_GREY_HEIGHT_RANGE = (1.3, 6.0)     # of the median text-line height
_GREY_WIDTH_RANGE = (0.4, 6.0)      # likewise
_GREY_FILL_RANGE = (0.2, 0.8)       # share of its box

# The world outside the page — the scanner bed and the hand holding the
# book — is always connected to the scan border through non-paper pixels:
# far darker than paper (background, crease shadows) or warmer than paper
# (flesh reads R-B ≈ +40..+75 on the sample library while both ink and
# paper sit within a few levels of neutral; on mask overlays the warm rule
# traces the hand exactly). Flood-filling that material from the border
# isolates it at PIXEL level, before components are formed, so a thumb on
# an otherwise blank page cannot become "the content", and a fist that
# merges with a text line costs that line nothing but the touching
# pixels. Print is never border-connected: a paper margin always
# separates it from the scan edge. The close bridges bright rims (a
# fingernail's highlight) so the whole hand stays one region. Only
# paper-bright scans take this path: on covers and dark art the paper
# estimate itself is meaningless.
#
# The dark delta must clear paper shading: a page curling away from the
# camera shades its bottom to ~32-47 levels below paper, and at a lower
# delta that shading joins the border region, swallowing any text it
# touches and splotching the paint-over. Crease shadows (155+) and the
# scanner bed clear 90 easily; flesh midtones that don't are warm.
_FOREIGN_DARK_DELTA = 90
_FOREIGN_WARM_DELTA = 30
# Paper itself can be tinted toward an edge (a pinkish cast along the bottom
# of a page reads +30..+44 over the page's median), and once tinted paper
# counts as foreign the region runs straight into the text. Flesh always has
# a strongly warm core (medians +48..+100), so weakly warm pixels only count
# within a short reach of one: enough for a hand's pale rim, never enough to
# carry the region across a tinted margin.
_FOREIGN_WARM_CORE_DELTA = 48
_FOREIGN_WARM_REACH_FRAC = 0.012    # of the scan height
_FOREIGN_CLOSE_PX = 5
_FOREIGN_MAX_FRAC = 0.9
# A page held in front of the scanner bed: bed and hand can fill nearly half
# the scan, so the scan as a whole is not "mostly paper-bright" although
# what lies inside them is. The scan still counts as paper when the part not
# connected to the border is this large and this bright.
_HELD_PAGE_MIN_FRAC = 0.4
_HELD_PAGE_BRIGHT_FRAC = 0.85
# A removed region this large and mostly this black is the scanner bed, so the
# hand is a hand: the design-page guard below does not apply.
_BED_LEVEL = 40
_BED_MIN_FRAC = 0.5
_BED_MIN_AREA_FRAC = 0.1               # of the scan, bed and hand together
# A border-connected region that carries this many letter-like marks is not
# (only) a hand: it is tinted paper or a cover's title band. It is left in
# place, since a visible hand is a smaller loss than erased text, and the page
# is reported with a low confidence. On the sample library real hands and
# scanner bed carry no such marks at all.
_COVERED_PRINT_MIN_MARKS = 10
_COVERED_PRINT_ROW_MARKS = 5        # marks close together on one line
_COVERED_PRINT_CONFIDENCE = 0.4
# A fingertip whose tip is bleached to paper white, or that a deskewed scan's
# blank corner cuts off, does not reach the scan border. It is still removed
# when it is strongly warm, close to a side of the scan, no larger than a
# fingertip and clear of the text column (a highlighted word is not).
_FINGERTIP_MAX_GAP_FRAC = 0.05      # of the scan width, to the side
_FINGERTIP_MAX_WIDTH_FRAC = 0.2
_FINGERTIP_MAX_HEIGHT_FRAC = 0.12
_FINGERTIP_MIN_AREA_FRAC = 0.0003
# A scan far wider than a page shows the hand on the far side of the page's
# edge. In harsh black-and-white scans neither hand nor bed has a tone to go
# by, but the edge is a dark line down the whole scan with print on one side
# of it only.
_SPREAD_MIN_ASPECT = 0.95
_SPREAD_LINE_ROWS = 0.85            # share of rows in which the line shows
_SPREAD_LINE_BAND = 0.04            # how far it may lean, of the scan width
_SPREAD_LINE_PIECE = 0.05           # taller than any letter, of the height
_SPREAD_LINE_RANGE = (0.25, 0.75)
_SPREAD_MAX_OTHER_MARKS = 0.1       # letter-like marks beyond it
# Design-page guard: on a cover, warm or dark design (a tan title band,
# a frame touching the clipped scan edge) is border-connected exactly
# like a hand, and no geometric test separates the two reliably. What
# does separate them is what the subtraction would leave behind: a page
# that loses a large share of its ink yet keeps substantial, strongly
# dark print is a designed page losing design, not a held page losing a
# hand (a hand-dominated page is blank-ish — what remains is faint
# show-through — and a hand on a text page is a small share of the ink).
_DESIGN_MAX_REMOVED_SHARE = 0.4
_DESIGN_MIN_KEPT_FRAC = 0.002       # of the scan area, in ink pixels
_DESIGN_MIN_KEPT_DELTA = 120
# When painting foreign material out of the cropped image, a piece that
# reaches the crop-box centre or covers most of the box is not a hand (a
# hand never reaches the middle of a page it is holding) but possibly
# clipped artwork — leave it visible. The dilation covers the pale
# anti-aliased halo around flesh before inpainting.
_PAINT_MAX_AREA_FRAC = 0.5
_PAINT_DILATE_PX = 15
_PAINT_INPAINT_RADIUS = 3


def _is_paperish(gray: np.ndarray) -> bool:
    return float((gray > _BLANK_BRIGHT_LEVEL).mean()) >= _BLANK_BRIGHT_FRAC


def _foreign_border_mask(image: np.ndarray, gray: np.ndarray,
                         paper: float) -> np.ndarray:
    """Pixels connected to the scan border through non-paper material: the
    scanner bed and the hand holding the page. See _FOREIGN_* above."""
    kernel = np.ones((_FOREIGN_CLOSE_PX, _FOREIGN_CLOSE_PX), np.uint8)
    foreign = gray < paper - _FOREIGN_DARK_DELTA
    if image.ndim == 3:
        rb = image[..., 0].astype(np.int16) - image[..., 2].astype(np.int16)
        bright = gray >= paper - 20
        paper_rb = float(np.median(rb[bright])) if bright.any() else 0.0
        core = (rb >= paper_rb + _FOREIGN_WARM_CORE_DELTA).astype(np.uint8)
        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, kernel)
        reach = 2 * max(1, int(_FOREIGN_WARM_REACH_FRAC * gray.shape[0])) + 1
        near = cv2.dilate(core, np.ones((reach, reach), np.uint8)) > 0
        foreign |= near & (rb >= paper_rb + _FOREIGN_WARM_DELTA)
    m = cv2.morphologyEx(foreign.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, lbl = cv2.connectedComponents(m, connectivity=8)
    border = np.unique(np.concatenate(
        [lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
    border = border[border != 0]
    if border.size == 0:
        return np.zeros(gray.shape, bool)
    mask = np.isin(lbl, border)
    if mask.mean() > _FOREIGN_MAX_FRAC:   # paper estimate went wrong
        return np.zeros(gray.shape, bool)
    return mask


def _fingertips(image: np.ndarray, gray: np.ndarray, paper: float,
                ink: np.ndarray, foreign: np.ndarray | None,
                ) -> np.ndarray | None:
    """Fingertips near a side of the scan that do not touch its border, and
    so are not in *foreign* yet, or None. See _FINGERTIP_*."""
    if image.ndim != 3:
        return None
    h, w = gray.shape
    rb = image[..., 0].astype(np.int16) - image[..., 2].astype(np.int16)
    bright = gray >= paper - 20
    paper_rb = float(np.median(rb[bright])) if bright.any() else 0.0
    kernel = np.ones((_FOREIGN_CLOSE_PX, _FOREIGN_CLOSE_PX), np.uint8)
    warm = cv2.morphologyEx(
        (rb >= paper_rb + _FOREIGN_WARM_CORE_DELTA).astype(np.uint8),
        cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(warm, cv2.MORPH_CLOSE, kernel), connectivity=8)
    found, column = [], None
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < _FINGERTIP_MIN_AREA_FRAC * h * w \
                or bw > _FINGERTIP_MAX_WIDTH_FRAC * w \
                or bh > _FINGERTIP_MAX_HEIGHT_FRAC * h \
                or min(x, w - x - bw) > _FINGERTIP_MAX_GAP_FRAC * w:
            continue
        if foreign is not None:
            box = np.s_[y:y + bh, x:x + bw]
            if foreign[box][labels[box] == i].mean() > 0.5:
                continue
        if column is None:
            marks = covered_print_marks(gray, ink, np.ones(gray.shape, bool))
            if not len(marks):
                return None     # no text to tell a finger from design by
            column = np.percentile(marks[:, 0], (1, 99))
        if x + bw < column[0] or x > column[1]:
            found.append(i)
    if not found:
        return None
    # The shadow along its lower edge belongs to it
    chosen = np.zeros(n, np.uint8)
    chosen[found] = 1
    tip = chosen[labels]
    reach = 2 * max(1, int(_FOREIGN_WARM_REACH_FRAC * h)) + 1
    near = cv2.dilate(tip, np.ones((reach, reach), np.uint8)) > 0
    return near & ((tip > 0) | (gray < paper - 20)
                   | (rb >= paper_rb + _FOREIGN_WARM_DELTA))


def _beyond_page_edge(gray: np.ndarray, ink: np.ndarray) -> np.ndarray | None:
    """The part of a wide scan beyond the edge of the page, or None. See
    _SPREAD_*."""
    h, w = gray.shape
    if w < _SPREAD_MIN_ASPECT * h:
        return None
    dark = (gray < _BLANK_BRIGHT_LEVEL - 30).astype(np.uint8)
    band = max(5, int(_SPREAD_LINE_BAND * w))
    rows = cv2.dilate(dark, np.ones((1, band), np.uint8)).mean(axis=0)
    first, last = (int(f * w) for f in _SPREAD_LINE_RANGE)
    x = first + int(np.argmax(rows[first:last]))
    if rows[x] < _SPREAD_LINE_ROWS:
        return None
    marks = covered_print_marks(gray, ink, np.ones(gray.shape, bool))
    left = int((marks[:, 0] < x).sum())
    right = len(marks) - left
    if len(marks) < _PRINT_ROW_MARKS \
            or min(left, right) > _SPREAD_MAX_OTHER_MARKS * len(marks):
        return None
    beyond = np.zeros(gray.shape, bool)
    if left > right:
        beyond[:, max(0, x - band):] = True
    else:
        beyond[:, :x + band] = True
    # The line leans, so the strip around it can hold the ends of text lines
    strip = slice(max(0, x - band), x + band)
    beyond[:, strip] &= dark[:, strip] > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        beyond.astype(np.uint8), connectivity=8)
    # What hangs together with the far side, and the pieces of the line
    gone = stats[:, cv2.CC_STAT_HEIGHT] > _SPREAD_LINE_PIECE * h
    gone[np.unique(labels[:, -1 if left > right else 0])] = True
    gone[0] = False
    return gone[labels]


def _design_checked(foreign: np.ndarray, gray: np.ndarray, paper: float,
                    ink: np.ndarray) -> np.ndarray | None:
    """*foreign*, or None when it should not be applied:
    nothing to remove, or the design-page guard fired (see _DESIGN_*)."""
    removed = (ink > 0) & foreign
    removed_px = int(removed.sum())
    if not removed_px:
        return None
    kept = (ink > 0) & ~foreign
    kept_px = int(kept.sum())
    share = removed_px / float(removed_px + kept_px)
    if share > _DESIGN_MAX_REMOVED_SHARE \
            and kept_px > _DESIGN_MIN_KEPT_FRAC * gray.size:
        kept_delta = paper - float(np.median(gray[kept]))
        if kept_delta >= _DESIGN_MIN_KEPT_DELTA:
            return None
    return foreign


def _removal_mask(image: np.ndarray, gray: np.ndarray, ink: np.ndarray,
                  ) -> tuple[bool, np.ndarray | None, int]:
    """(is this a scan of a paper page, foreign mask to remove or None,
    letter-like marks on regions left in place because they carry print).

    compute() and apply() both decide through here, so what is painted out
    is exactly what was left out of the crop box."""
    paper = float(np.percentile(gray, 75))
    paperish, foreign, print_marks = _border_removal(image, gray, ink, paper)
    if paperish:
        for extra in (_fingertips(image, gray, paper, ink, foreign),
                      _beyond_page_edge(gray, ink)
                      if foreign is None or foreign.mean() < _BED_MIN_AREA_FRAC
                      else None):
            if extra is not None:
                foreign = extra if foreign is None else foreign | extra
    return paperish, foreign, print_marks


def _border_removal(image: np.ndarray, gray: np.ndarray, ink: np.ndarray,
                    paper: float) -> tuple[bool, np.ndarray | None, int]:
    """_removal_mask for what is connected to the scan border by its tone."""
    foreign = _foreign_border_mask(image, gray, paper)
    # Judged on what is left, not on the whole scan: a hand can be as bright
    # as paper.
    rest = ~foreign
    held = bool(foreign.any()) and rest.mean() >= _HELD_PAGE_MIN_FRAC and \
        float((gray[rest] > _BLANK_BRIGHT_LEVEL).mean()) \
        >= _HELD_PAGE_BRIGHT_FRAC
    if not held and not _is_paperish(gray):
        return False, None, 0
    on_bed = held and foreign.mean() >= _BED_MIN_AREA_FRAC and \
        float((gray[foreign] < _BED_LEVEL).mean()) >= _BED_MIN_FRAC
    foreign, print_marks = _without_print(foreign, gray, ink)
    if on_bed and foreign.any():
        return True, foreign, print_marks
    return True, _design_checked(foreign, gray, paper, ink), print_marks


def covered_print_marks(gray: np.ndarray, ink: np.ndarray, mask: np.ndarray,
                        contrast: float = 60) -> np.ndarray:
    """Centres, one (x, y) row each, of the letter-like marks (letter-sized,
    on a light background and darker than it by *contrast*) lying at least 80%
    under *mask*. Only marks that stand in a row with others count: letters
    do, creases in skin do not."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ink > 0).astype(np.uint8))
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    count = np.maximum(np.bincount(ids, minlength=n), 1)
    inside = np.bincount(ids, weights=mask[ys, xs], minlength=n) / count
    mean = np.bincount(ids, weights=gray[ys, xs], minlength=n) / count

    # Local background: the brightest grey nearby, at quarter resolution.
    h, w = gray.shape
    small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    back = cv2.resize(cv2.dilate(small, np.ones((9, 9), np.uint8)), (w, h))
    bw, bh = stats[:, 2], stats[:, 3]
    cx = np.minimum(stats[:, 0] + bw // 2, w - 1)
    cy = np.minimum(stats[:, 1] + bh // 2, h - 1)
    local = back[cy, cx].astype(float)

    letter = ((bh > h * .004) & (bh < h * .02)
              & (bw > h * .0015) & (bw < h * .05)
              & (local > 110) & (local - mean > contrast))
    letter[0] = False
    ids = np.flatnonzero(letter & (inside > .8))
    if ids.size < _COVERED_PRINT_ROW_MARKS:
        return np.zeros((0, 2), int)
    x, y = stats[ids, 0] + bw[ids] / 2.0, stats[ids, 1] + bh[ids] / 2.0
    in_row = (np.abs(y[:, None] - y[None]) < h * .003) \
        & (np.abs(x[:, None] - x[None]) < h * .05)
    keep = in_row.sum(axis=1) >= _COVERED_PRINT_ROW_MARKS
    return np.stack([x, y], axis=1)[keep].astype(int)


def _off_the_border(ink: np.ndarray) -> np.ndarray:
    """*ink* without the pieces that reach the image border. Print does not,
    but deskew smears a scan's outermost pixels into a row of short streaks
    there, as large as letters."""
    _, labels = cv2.connectedComponents((ink > 0).astype(np.uint8))
    touching = np.zeros(labels.max() + 1, bool)
    for edge in (labels[:2], labels[-2:], labels[:, :2], labels[:, -2:]):
        touching[np.unique(edge)] = True
    touching[0] = False
    return np.where(touching[labels], 0, ink).astype(ink.dtype)


def _without_print(mask: np.ndarray, gray: np.ndarray, ink: np.ndarray,
                   ) -> tuple[np.ndarray, int]:
    """(*mask* minus its regions that carry print, letter-like marks found
    on those regions). See _COVERED_PRINT_*."""
    marks = covered_print_marks(gray, _off_the_border(ink), mask)
    if len(marks) < _COVERED_PRINT_MIN_MARKS:
        return mask, 0
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    # A mark's centre can fall in a hole of the mask (the inside of an "o")
    grown = cv2.dilate(labels.astype(np.float32),
                       np.ones((15, 15), np.uint8)).astype(int)
    per_region = np.bincount(grown[marks[:, 1], marks[:, 0]], minlength=n)
    per_region[0] = 0
    printed = np.flatnonzero(per_region >= _COVERED_PRINT_MIN_MARKS)
    if not printed.size:
        return mask, 0
    return mask & ~np.isin(labels, printed), int(per_region[printed].sum())


def _in_border_band(box: list[int], w: int, h: int) -> bool:
    l, t, r, b = box
    return (r <= _BORDER_BAND_FRAC * w or l >= (1 - _BORDER_BAND_FRAC) * w
            or b <= _BORDER_BAND_FRAC * h or t >= (1 - _BORDER_BAND_FRAC) * h)


def _first_edge(frac: np.ndarray) -> int | None:
    """Index of the first paper-edge hit in *frac*: either a strongly dark
    single row/column (a crisp 1-px edge line) or _PAGE_EDGE_RUN consecutive
    moderately dark ones (a shadow band)."""
    strong = np.flatnonzero(frac >= _PAGE_EDGE_STRONG_FRAC)
    hit = frac >= _PAGE_EDGE_DARK_FRAC
    sustained = None
    if hit.size >= _PAGE_EDGE_RUN:
        conv = np.convolve(hit.astype(np.int32),
                           np.ones(_PAGE_EDGE_RUN, dtype=np.int32), mode="valid")
        idx = np.flatnonzero(conv == _PAGE_EDGE_RUN)
        sustained = int(idx[0]) if idx.size else None
    candidates = [c for c in (int(strong[0]) if strong.size else None, sustained)
                  if c is not None]
    return min(candidates) if candidates else None


def _detect_page_box(gray: np.ndarray, text_box: list[int],
                     warnings: list[str]) -> list[int]:
    """Locate the physical paper boundary around *text_box*.

    Sides where no edge is found extend to the scan border (the paper is
    clipped by, or fills, the scan there).
    """
    h, w = gray.shape
    l, t, r, b = (int(v) for v in text_box)
    # Paper brightness from the text box interior — a high percentile so a
    # dense text block (or figure) cannot drag the estimate down to ink level
    interior = gray[t:b, l:r]
    paper = float(np.percentile(interior, 85)) if interior.size \
        else float(np.median(gray))
    dark = gray < paper - _PAGE_EDGE_DARK_DELTA

    col_frac = dark[t:b, :].mean(axis=0) if b > t else np.zeros(w)
    row_frac = dark[:, l:r].mean(axis=1) if r > l else np.zeros(h)

    # Start each walk one pixel out: the box is measured on ink extents, so
    # the adjacent row/column holds at most sparse antialiasing, never a
    # mostly-dark profile.
    hit_r = _first_edge(col_frac[min(w, r + 1):])
    hit_l = _first_edge(col_frac[max(0, l - 1)::-1])
    hit_b = _first_edge(row_frac[min(h, b + 1):])
    hit_t = _first_edge(row_frac[max(0, t - 1)::-1])

    box = [
        0 if hit_l is None else max(0, l - 1 - hit_l + 1),
        0 if hit_t is None else max(0, t - 1 - hit_t + 1),
        w if hit_r is None else min(w, r + 1 + hit_r),
        h if hit_b is None else min(h, b + 1 + hit_b),
    ]

    # Implausibly wide paper: an invisible edge (flush facing page) was
    # missed. Pull the side with the larger text gap in to mirror the
    # opposite side's margin.
    for _ in range(2):
        if box[2] - box[0] <= _MAX_PAGE_ASPECT * (box[3] - box[1]):
            break
        gap_l, gap_r = l - box[0], box[2] - r
        if gap_l > gap_r:
            box[0] = l - gap_r
        else:
            box[2] = r + gap_l
        warnings.append("Paper box wider than a plausible page; "
                        "assumed symmetric side margins.")
    return box


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    bs = min(31, min(h, w) - (1 - min(h, w) % 2))
    bs = max(3, bs if bs % 2 == 1 else bs - 1)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bs, 15,
    )
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _trim_stray_marks(comps: list[dict], w: int, h: int,
                      warnings: list[str]) -> list[dict]:
    """Iteratively drop small components that alone push out a box edge and
    sit clearly apart from the remaining content."""
    kept = list(comps)
    total_ink = sum(c["area"] for c in kept) or 1
    for _ in range(8):
        if len(kept) <= 1:
            break
        dropped = None
        for axis, dim in ((0, w), (1, h)):
            other, odim = 1 - axis, h if axis == 0 else w
            lo = min(c["box"][axis] for c in kept)
            hi = max(c["box"][axis + 2] for c in kept)
            for c in kept:
                if c["area"] / total_ink >= _STRAY_INK_SHARE:
                    continue
                rest = [o for o in kept if o is not c]
                if c["box"][axis] == lo and all(o["box"][axis] > lo for o in rest):
                    gap = min(o["box"][axis] for o in rest) - c["box"][axis + 2]
                elif c["box"][axis + 2] == hi and all(o["box"][axis + 2] < hi for o in rest):
                    gap = c["box"][axis] - max(o["box"][axis + 2] for o in rest)
                else:
                    continue
                if gap <= _STRAY_GAP_RATIO * dim:
                    continue
                # Aligned with the rest on the perpendicular axis → page
                # furniture (page number, header), not a stray mark
                slack = _STRAY_SPAN_SLACK * odim
                span_lo = min(o["box"][other] for o in rest) - slack
                span_hi = max(o["box"][other + 2] for o in rest) + slack
                centre = (c["box"][other] + c["box"][other + 2]) / 2.0
                if span_lo <= centre <= span_hi:
                    continue
                dropped = c
                break
            if dropped:
                break
        if not dropped:
            break
        kept.remove(dropped)
        warnings.append("Ignored an isolated stray mark outside the text region.")
    return kept


def _number_columns(beside: list[dict], column: list[dict], line_h: float,
                    w: int, is_print) -> list[dict]:
    """The blobs of *beside* that form a column of numbers next to the text
    *column*. See _NUMBERS_*."""
    left = min(c["box"][0] for c in column)
    right = max(c["box"][2] for c in column)

    def level_with_text(c: dict) -> bool:
        centre = (c["box"][1] + c["box"][3]) / 2.0
        return any(o["box"][1] <= centre <= o["box"][3] for o in column)

    found = []
    for side in ([c for c in beside if c["box"][2] <= left],
                 [c for c in beside if c["box"][0] >= right]):
        side = [c for c in side if level_with_text(c)
                and max(left - c["box"][2], c["box"][0] - right)
                <= _NUMBERS_MAX_GAP_FRAC * w]
        printed = [c for c in side if is_print(c)]
        # Notes in the margin line up as well, but run wider than a number
        if len(printed) < _NUMBERS_MIN or any(
                c["box"][2] - c["box"][0] > _FURNITURE_MAX_WIDTH * line_h
                for c in printed):
            continue
        best: list[dict] = []
        for edge in (0, 2):         # numbers align on the left or on the right
            for c in printed:
                group = [o for o in printed if abs(o["box"][edge]
                         - c["box"][edge]) <= _NUMBERS_ALIGN * line_h]
                best = max(best, group, key=len)
        if len(best) >= _NUMBERS_MIN:
            found += best
    return found


def _join_halves(comps: list[dict], bits: list[dict], labels: np.ndarray,
                 line_h: float, may_be_number) -> list[dict]:
    """Make one blob of the two halves of a digit, in *labels* too, and return
    the blobs that went into another. *bits*: pieces too small to be a blob by
    themselves. *may_be_number* says of a box whether a page number may stand
    there. See _HALVES_*."""
    narrow = sorted((c for c in comps + bits
                     if c["box"][3] - c["box"][1] < line_h
                     and c["box"][2] - c["box"][0]
                     <= _FURNITURE_MAX_WIDTH * line_h),
                    key=lambda c: c["box"][1])
    gone: list[dict] = []
    for i, upper in enumerate(narrow):
        if upper in gone:
            continue
        for lower in narrow[i + 1:]:
            a, b = upper["box"], lower["box"]
            gap = b[1] - a[3]
            if b[1] - a[1] > line_h:
                break
            width = min(a[2] - a[0], b[2] - b[0])
            if lower in gone or upper in bits and lower in bits \
                    or not 0 <= gap <= _HALVES_MAX_GAP * line_h \
                    or b[3] - a[1] > _HALVES_MAX_HEIGHT * line_h \
                    or min(a[2], b[2]) - max(a[0], b[0]) \
                    < _HALVES_MIN_OVERLAP * width \
                    or not may_be_number(tuple(_union(list(a), b))):
                continue
            keep, other = (lower, upper) if upper in bits else (upper, lower)
            x0, y0, x1, y1 = other["box"]
            part = labels[y0:y1, x0:x1]
            part[part == other["id"]] = keep["id"]
            keep["box"] = tuple(_union(list(a), b))
            keep["area"] += other["area"]
            gone.append(other)
            break
    return gone


def _grey_print(image: np.ndarray, gray: np.ndarray,
                foreign: np.ndarray | None, box: list[int], line_h: float,
                ) -> list[tuple]:
    """The boxes of large grey letters that reach out above or below *box*.
    See _GREY_*."""
    h, w = gray.shape
    reach = int(_GREY_REACH_FRAC * h)
    inside = int(_GREY_HEIGHT_RANGE[1] * line_h)
    slack = int(_COLUMN_SLACK_FRAC * w)
    # The paper around it is needed too
    x0, x1 = max(0, box[0] - 4 * slack), min(w, box[2] + 4 * slack)
    found = []
    for y0, y1 in ((box[1] - reach, box[1] + inside),
                   (box[3] - inside, box[3] + reach)):
        y0, y1 = max(0, y0), min(h, y1)
        part = gray[y0:y1, x0:x1]
        smooth = cv2.medianBlur(part, 5)
        small = cv2.resize(smooth, None, fx=.125, fy=.125,
                           interpolation=cv2.INTER_AREA)
        # Wider than a stroke of such a letter
        k = max(3, int(round(inside / 2 / 8))) | 1
        paper = cv2.blur(cv2.morphologyEx(
            small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), (k, k))
        depth = cv2.resize(paper, (x1 - x0, y1 - y0)).astype(np.int16) - smooth
        dark = depth > _GREY_SOFT_DELTA
        if foreign is not None:
            dark &= ~foreign[y0:y1, x0:x1]
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            dark.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            whole = (x0 + x, y0 + y, x0 + x + bw, y0 + y + bh)
            if not (_GREY_HEIGHT_RANGE[0] * line_h <= bh
                    <= _GREY_HEIGHT_RANGE[1] * line_h
                    and _GREY_WIDTH_RANGE[0] * line_h <= bw
                    <= _GREY_WIDTH_RANGE[1] * line_h
                    and _GREY_FILL_RANGE[0] <= area / (bw * bh)
                    <= _GREY_FILL_RANGE[1]) \
                    or whole[1] >= box[1] and whole[3] <= box[3] \
                    or whole[0] < box[0] - slack or whole[2] > box[2] + slack \
                    or min(x, y) <= 0 or y + bh >= y1 - y0 \
                    or whole[1] <= 1 or whole[3] >= h - 1:
                continue
            at = np.s_[y - 1:y + bh + 1, max(0, x - 1):x + bw + 1]
            letter = (labels[at] == i).astype(np.uint8)
            core = cv2.erode(letter, np.ones((5, 5), np.uint8)) > 0
            if core.sum() < 0.2 * area:
                continue            # nothing but edge
            tone = depth[at][core]
            deep = float(np.median(tone))
            if not _GREY_DEPTH_RANGE[0] <= deep <= _GREY_DEPTH_RANGE[1] \
                    or float(tone.std()) > _GREY_MAX_SPREAD:
                continue
            if _edge_slope(part[at], letter) < _GREY_MIN_SHARP * deep:
                continue
            if image.ndim == 3:
                rb = image[y0:y1, x0:x1][at].astype(np.int16)
                rb = rb[..., 0] - rb[..., 2]
                around = cv2.dilate(letter, np.ones((9, 9), np.uint8)) == 0
                if float(np.median(rb[core])) - (
                        float(np.median(rb[around])) if around.any() else 0.0
                        ) > _GREY_MAX_WARM:
                    continue
            found.append(whole)
    return found


def _edge_slope(gray: np.ndarray, letter: np.ndarray) -> float:
    """How steep the edge of *letter* (a mask) typically is, in grey levels
    per pixel."""
    soft = cv2.GaussianBlur(gray, (0, 0), 1)
    slope = np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0),
                     cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / 8
    kernel = np.ones((5, 5), np.uint8)
    edge = cv2.morphologyEx(letter, cv2.MORPH_GRADIENT, kernel) > 0
    return float(np.median(cv2.dilate(slope, kernel)[edge]))


def _crosses(inner: tuple, box: list[int]) -> bool:
    """*inner* lies partly inside and partly outside *box*."""
    l, t, r, b = inner
    return l < box[2] and r > box[0] and t < box[3] and b > box[1] \
        and (l < box[0] or t < box[1] or r > box[2] or b > box[3])


def _union(box: list[int], other: tuple) -> list[int]:
    return [min(box[0], other[0]), min(box[1], other[1]),
            max(box[2], other[2]), max(box[3], other[3])]


def _pieces_across_edge(gray: np.ndarray, foreign: np.ndarray | None,
                        text: np.ndarray, box: list[int], line_h: float):
    """(pieces, cut): the boxes of the pieces across the edge of *box* that
    belong to its *text* (a mask), and the number of ink pixels cut on the
    worst side. See _EDGE_*."""
    line_h = min(line_h, _EDGE_MAX_LINE * gray.shape[0])
    reach = max(3, int(round(line_h)))
    dot = max(2, int(round(_EDGE_DOT_REACH * line_h)))
    h, w = gray.shape
    pad = reach + 2
    x0, y0 = max(0, box[0] - pad), max(0, box[1] - pad)
    x1, y1 = min(w, box[2] + pad), min(h, box[3] + pad)
    part = gray[y0:y1, x0:x1]
    # Local paper: the brightest grey nearby, at quarter resolution
    small = cv2.resize(part, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    paper = cv2.resize(cv2.dilate(small, np.ones((9, 9), np.uint8)),
                       (x1 - x0, y1 - y0)).astype(np.int16)
    depth = paper - part
    if foreign is not None:         # painted over, with what is next to it
        near = cv2.dilate(foreign[y0:y1, x0:x1].astype(np.uint8), np.ones(
            (_PAINT_DILATE_PX, _PAINT_DILATE_PX), np.uint8))
        depth[near > 0] = 0
    ink = depth > _EDGE_INK_DELTA
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (depth > _EDGE_SOFT_DELTA).astype(np.uint8), connectivity=8)
    l, t, r, b = box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0
    inked = np.zeros(len(stats), bool)
    inked[np.unique(labels[ink])] = True
    size = np.maximum(stats[:, 2], stats[:, 3])
    ink &= (size > _EDGE_LETTER_RANGE[0] * line_h)[labels]
    stroke = (size > _EDGE_STROKE_MIN * line_h) \
        & (size < _EDGE_LETTER_RANGE[1] * line_h)
    letter = inked & stroke & (size > _EDGE_LETTER_RANGE[0] * line_h)
    own = np.zeros(len(stats), bool)
    own[np.unique(labels[text[y0:y1, x0:x1]])] = True
    pieces, cut = set(), 0
    for along, inside, outside in (
            ((slice(t, b), None), (0, l), (0, l - 1)),
            ((None, slice(l, r)), (1, t), (1, t - 1)),
            ((slice(t, b), None), (0, r - 1), (0, r)),
            ((None, slice(l, r)), (1, b - 1), (1, b))):
        if not 0 <= outside[1] < labels.shape[1 - outside[0]]:
            continue                # the scan ends here
        at = lambda line: (along[0], line[1]) if line[0] == 0 \
            else (line[1], along[1])
        both = (labels[at(inside)] > 0) & (labels[at(outside)] > 0)
        here = np.unique(labels[at(outside)][both])
        if along[0] is None and letter[here].sum() >= _EDGE_ROW:
            own[here[letter[here]]] = True
        pieces |= set(here.tolist())
        cut = max(cut, int((ink[at(inside)] & ink[at(outside)]).sum()))
        strokes = here[stroke[here]]
        if len(strokes) >= _EDGE_ROW:
            cut = max(cut, int((both & stroke[labels[at(outside)]]).sum()))
    # Dots wholly above the first line
    lower = stats[:, 1] + stats[:, 3]
    for i in np.flatnonzero(inked & (size <= _EDGE_DOT_SIZE * line_h)
                            & (lower <= t)
                            & (lower >= t - _EDGE_DOT_GAP * line_h)):
        x, bw = stats[i, 0], stats[i, 2]
        if l <= x and x + bw <= r and text[
                box[1]:box[1] + dot, x0 + x:x0 + x + bw].any():
            pieces.add(int(i))
    out = []
    for i in pieces:
        if not inked[i]:
            continue
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        whole = (x0 + x, y0 + y, x0 + x + bw, y0 + y + bh)
        beside = max(box[0] - whole[0], whole[2] - box[2])
        above = max(box[1] - whole[1], whole[3] - box[3])
        if whole[0] <= 0 or whole[1] <= 0 or whole[2] >= w or whole[3] >= h:
            continue
        if max(beside, above) <= reach if own[i] \
                else beside <= 0 and above <= dot:
            out.append(whole)
    return out, cut


def _whole_letters(gray: np.ndarray, foreign: np.ndarray | None,
                   text: np.ndarray, box: list[int], line_h: float,
                   ) -> tuple[list[int], int]:
    """(*box* grown to the end of the letters on its edge, ink pixels that are
    still cut)."""
    for _ in range(2):              # what was let in can cross another side
        pieces, _ = _pieces_across_edge(gray, foreign, text, box, line_h)
        grown = box
        for piece in pieces:
            grown = _union(grown, piece)
        if grown == box:
            break
        box = grown
    return box, _pieces_across_edge(gray, foreign, text, box, line_h)[1]


def _blank_page_result(gray: np.ndarray, warnings: list[str], message: str,
                       foreign: np.ndarray | None = None) -> ToolResult:
    """Fallback for pages with no printed content: crop to the physical
    paper (walked outward from a central seed) so the margin stage still
    emits a properly-sized blank page instead of a crop of a shadow."""
    h, w = gray.shape
    left, right = 0, w
    if foreign is not None:
        # The page need not be at the centre of the scan when it is held in
        # front of the scanner bed: seed from the columns that are paper.
        paper_cols = np.flatnonzero(foreign.mean(axis=0) < 0.5)
        if paper_cols.size:
            left, right = int(paper_cols[0]), int(paper_cols[-1]) + 1
    quarter = (right - left) // 4
    seed = [left + quarter, h // 4, right - quarter, 3 * h // 4]
    page_box = _detect_page_box(gray, seed, warnings)
    # Without a single sharp edge on it the paper is blank for certain, and
    # the last stage can leave out its shading and show-through.
    from pipeline.book.blank_pages import SHARP_BLANK, central_sharp_fraction
    l, t, r, b = page_box
    blank = central_sharp_fraction(gray[t:b, l:r]) < SHARP_BLANK
    return ToolResult(
        stage="crop", tool_name="tight_text_crop",
        params={"crop_box": list(page_box), "page_box": list(page_box),
                "image_size": [w, h], "blank": blank},
        confidence=_BLANK_CONFIDENCE,
        warnings=warnings + [message],
    )


def compute(image: np.ndarray, params: dict) -> ToolResult:
    margin = int(params.get("margin_px", 0))
    min_blob = int(params.get("min_blob_area_px", 80))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
    warnings: list[str] = []

    ink = _ink_mask(gray)

    # Remove the hand and the scanner bed at pixel level before any
    # component is formed (see _FOREIGN_* above).
    paper = float(np.percentile(gray, 75))
    paperish, foreign, print_marks = _removal_mask(image, gray, ink)
    if foreign is not None:
        ink[foreign] = 0
        warnings.append(
            "Ignored material connected to the scan border "
            "(hand or scanner bed)."
        )

    # Merge characters/words into line blobs (horizontal close only — it
    # does not extend the ink's true extents)
    wk = max(15, int(round(0.015 * w)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    comps, bits = [], []
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, j]) for j in range(5))
        if area >= min_blob / 4:
            (comps if area >= min_blob else bits).append(
                {"id": i, "box": (x, y, x + bw, y + bh), "area": area})

    if not comps:
        if paperish:
            return _blank_page_result(
                gray, warnings, "No content detected; cropped to the paper.",
                foreign)
        return ToolResult(
            stage="crop", tool_name="tight_text_crop",
            params={"crop_box": [0, 0, w, h], "page_box": [0, 0, w, h],
                    "image_size": [w, h]},
            confidence=0.0,
            warnings=warnings + ["No content detected; using full image."],
        )
    total_ink_all = sum(c["area"] for c in comps)

    # Border-touching blobs are usually scanner shadow, not content
    interior = [c for c in comps
                if c["box"][0] > 0 and c["box"][1] > 0
                and c["box"][2] < w and c["box"][3] < h]
    if interior:
        if len(interior) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(interior)} blob(s) touching the image border."
            )
        comps = interior
    else:
        warnings.append("All content blobs touch the image border; kept them anyway.")

    # Long hairline blobs are page-edge shadows or fold lines, not text.
    # The width allowance scales with the scan so the soft shadow band that
    # hugs a page-edge line (several px wide at 300 DPI) is caught too.
    # Vertical hairlines take a lower aspect: a page-stack edge shows as a
    # BROKEN vertical dash line, and each dash is shorter than the 15:1 a
    # continuous fold line reaches, while no real content is a lone
    # near-vertical sliver (words merge into wide line blobs above).
    max_hair_w = max(3, int(0.004 * w))
    max_hair_h = max(3, int(0.004 * h))

    def _is_hairline(c: dict) -> bool:
        bw = c["box"][2] - c["box"][0]
        bh = c["box"][3] - c["box"][1]
        return (bh <= max_hair_h and bw >= 15 * bh) or \
               (bw <= max_hair_w and bh >= 8 * bw)

    found = comps       # before anything is dropped as not being text
    solid = [c for c in comps if not _is_hairline(c)]
    if solid:
        if len(solid) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(solid)} hairline blob(s) (page edges/folds)."
            )
        comps = solid

    # Faint blobs confined to the border band are holding fingers or
    # page-stack shadows, never content: real print is far darker.
    def _comp_ink(c: dict, channel: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = c["box"]
        sel = (labels[y0:y1, x0:x1] == c["id"]) & (ink[y0:y1, x0:x1] > 0)
        return channel[y0:y1, x0:x1][sel]

    def _ink_delta(c: dict) -> float:
        if "ink_delta" not in c:
            vals = _comp_ink(c, gray)
            c["ink_delta"] = paper - float(np.median(vals)) \
                if vals.size else 0.0
        return c["ink_delta"]

    max_width = max(c["box"][2] - c["box"][0] for c in comps)
    line_h = float(np.median(
        [c["box"][3] - c["box"][1] for c in comps
         if c["box"][2] - c["box"][0] >= _COLUMN_MIN_WIDTH_FRAC * max_width]))
    printed = [c["box"] for c in comps
               if c["box"][3] - c["box"][1] <= _PRINT_HEIGHT_RANGE[1] * line_h
               and c["box"][2] - c["box"][0]
               >= _PRINT_BESIDE_MIN_WIDTH * line_h]
    outer = [min(printed, key=lambda box: box[1]),
             max(printed, key=lambda box: box[3])] if printed else []

    def _beside_line(box: tuple) -> bool:
        centre = (box[1] + box[3]) / 2.0
        return any(top <= centre <= bottom and box != (x0, top, x1, bottom)
                   for x0, top, x1, bottom in outer)

    gone = _join_halves(comps, bits, labels, line_h, _beside_line)
    if gone:
        comps = [c for c in comps if c not in gone]
        found = [c for c in found if c not in gone]

    def _is_print(c: dict) -> bool:
        """See _PRINT_* above."""
        x0, y0, x1, y1 = c["box"]
        lo, hi = _PRINT_HEIGHT_RANGE
        if not (lo * line_h <= y1 - y0 <= hi * line_h
                and x1 - x0 >= _PRINT_MIN_WIDTH * line_h):
            return False
        sel = (labels[y0:y1, x0:x1] == c["id"]) & (ink[y0:y1, x0:x1] > 0)
        if not sel.any():
            return False
        around = gray[max(0, y0 - 8):y1 + 8, max(0, x0 - 8):x1 + 8]
        delta = float(np.percentile(around, 85)) \
            - float(np.percentile(gray[y0:y1, x0:x1][sel], 25))
        if delta < _PRINT_BESIDE_DELTA or \
                delta < _PRINT_LOCAL_DELTA and not _beside_line(c["box"]):
            return False
        if float(sel.mean()) >= _PRINT_MIN_FILL:
            return True
        _, _, marks, _ = cv2.connectedComponentsWithStats(
            sel.astype(np.uint8), connectivity=8)
        return int((marks[1:, 3] > 0.3 * line_h).sum()) >= 2

    dark = [c for c in comps
            if not (_in_border_band(list(c["box"]), w, h)
                    and _ink_delta(c) < _BAND_JUNK_DELTA
                    and not _is_print(c))]
    if dark:
        if len(dark) < len(comps):
            warnings.append(
                f"Ignored {len(comps) - len(dark)} faint blob(s) in the "
                f"border band (finger or page-edge shadow)."
            )
        comps = dark

    # A hand holding the page reaches past the border band; its pieces all
    # sit beside the text column, so anchor the column on the line-like
    # blobs and drop whatever lies wholly outside its horizontal span.
    # Exception: a page number printed in the outer margin (_FURNITURE_*).
    max_width = max(c["box"][2] - c["box"][0] for c in comps)
    core = [c for c in comps
            if c["box"][2] - c["box"][0] >= _COLUMN_MIN_WIDTH_FRAC * max_width]
    page_numbers: list[dict] = []
    if core:
        slack = _COLUMN_SLACK_FRAC * w
        span_l = min(c["box"][0] for c in core) - slack
        span_r = max(c["box"][2] for c in core) + slack
        beside = [c for c in comps
                  if c["box"][2] <= span_l or c["box"][0] >= span_r]
        column = [c for c in comps if c not in beside] or core
        first = min(column, key=lambda c: c["box"][1])["box"]
        last = max(column, key=lambda c: c["box"][3])["box"]

        def _is_page_number(c: dict) -> bool:
            x0, y0, x1, y1 = c["box"]
            level = _FURNITURE_LEVEL_SLACK * line_h
            centre = (y0 + y1) / 2.0
            return (x1 - x0 <= _FURNITURE_MAX_WIDTH * line_h
                    and max(span_l - x1, x0 - span_r)
                    <= _FURNITURE_MAX_GAP_FRAC * w
                    and (centre <= first[3] + level
                         or centre >= last[1] - level)
                    and _is_print(c))

        numbers = _number_columns(beside, column, line_h, w, _is_print)
        beside = [c for c in beside if c not in numbers]
        page_numbers = [c for c in beside if _is_page_number(c)]
        beside = [c for c in beside if c not in page_numbers]
        total_ink = sum(c["area"] for c in comps) or 1
        if beside and len(beside) < len(comps) and \
                sum(c["area"] for c in beside) / total_ink \
                < _COLUMN_JUNK_MAX_SHARE:
            warnings.append(
                f"Ignored {len(beside)} blob(s) beside the text column "
                f"(hand in frame or gutter junk)."
            )
            comps = [c for c in comps if c not in beside]

    comps = _trim_stray_marks(comps, w, h, warnings)

    # Tight box: measured on the raw ink pixels of the kept components,
    # not on their (closed) blob outlines
    keep_mask = np.isin(labels, [c["id"] for c in comps])
    ys, xs = np.nonzero((ink > 0) & keep_mask)
    if xs.size == 0:
        if paperish:
            return _blank_page_result(
                gray, warnings,
                "Kept components contained no ink; cropped to the paper.",
                foreign)
        return ToolResult(
            stage="crop", tool_name="tight_text_crop",
            params={"crop_box": [0, 0, w, h], "page_box": [0, 0, w, h],
                    "image_size": [w, h]},
            confidence=0.0,
            warnings=warnings + ["Kept components contained no ink; using full image."],
        )

    box = [
        max(0, int(xs.min()) - margin),
        max(0, int(ys.min()) - margin),
        min(w, int(xs.max()) + 1 + margin),
        min(h, int(ys.max()) + 1 + margin),
    ]

    area_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / float(h * w)

    # Blank-page guard: when the surviving "ink" is barely darker than paper
    # or carries no sharp edges, it is show-through or shadow, not print
    # (dark slivers inside the scanner-bed band or gutter are blurry too,
    # so the sharpness test covers them); a box confined to the border band
    # is a page-stack edge or finger whatever it looks like.
    from pipeline.book.blank_pages import central_sharp_fraction
    ink_delta = paper - float(np.median(gray[ys, xs]))
    box_sharp = central_sharp_fraction(gray[box[1]:box[3], box[0]:box[2]])
    if paperish and \
            (ink_delta < _MIN_INK_DELTA or box_sharp < _MIN_BOX_SHARP or
             _in_border_band(box, w, h)) and \
            len(covered_print_marks(gray, ink * keep_mask,
                                    np.ones(gray.shape, bool),
                                    _PRINT_ROW_CONTRAST)) < _PRINT_ROW_MARKS:
        return _blank_page_result(
            gray, warnings,
            "No printed content found (blank page or scan artefacts); "
            "cropped to the paper.", foreign)

    # Print that the box cuts through, although it was dropped above
    for _ in range(4):
        cut_off = [c for c in found if c not in comps
                   and _crosses(c["box"], box)
                   and not _is_hairline(c) and _is_print(c)]
        if not cut_off:
            break
        comps = comps + cut_off
        for c in cut_off:
            box = _union(box, c["box"])

    if paperish:
        for letter in _grey_print(image, gray, foreign, box, line_h):
            box = _union(box, letter)

    kept_share = sum(c["area"] for c in comps) / float(total_ink_all)
    confidence = round(min(1.0, kept_share), 3)
    if area_ratio < 0.05:
        confidence = round(confidence * 0.5, 3)
        warnings.append("Content box covers under 5% of the scan; verify the crop.")

    if print_marks:
        confidence = min(confidence, _COVERED_PRINT_CONFIDENCE)
        warnings.append(
            f"Kept a region at the scan border that carries about "
            f"{print_marks} letters; check for a hand or tinted paper.")

    text_box = box
    text = (ink > 0) & np.isin(labels, [c["id"] for c in comps])
    box, cut = _whole_letters(gray, foreign, text, box, line_h)

    # Horizontal extent of the text without a page number set beside it, so
    # the margin stage can centre the text itself on every page.
    column = [c for c in comps if c not in page_numbers] or comps
    column_x = [max(text_box[0], min(c["box"][0] for c in column) - margin),
                min(text_box[2], max(c["box"][2] for c in column) + margin)]
    column_x = [box[k] if x == text_box[k] else x
                for x, k in zip(column_x, (0, 2))]

    # A rule under the running header can be longer than the lines of text
    def _is_rule(c: dict) -> bool:
        x0, y0, x1, y1 = c["box"]
        return x1 - x0 >= _RULE_MIN_ASPECT * (y1 - y0) \
            and c["area"] <= max_hair_h * (x1 - x0) \
            and min(x1, box[2]) - max(x0, box[0]) \
            >= _RULE_MIN_INSIDE * (x1 - x0) \
            and (x1 - x0 >= _RULE_MIN_WIDTH * (box[2] - box[0])
                 or max(x1 - box[2], box[0] - x0) <= line_h)

    rules = [c for c in found if _crosses(c["box"], box) and _is_rule(c)]
    if rules:
        for c in rules:
            box = _union(box, c["box"])
        text |= (ink > 0) & np.isin(labels, [c["id"] for c in rules])
        box, cut = _whole_letters(gray, foreign, text, box, line_h)
    if paperish and cut >= _EDGE_CUT_PX:
        warnings.append(f"Ink on the edge of the crop ({cut} px): something "
                        f"may be cut off.")

    # Paper boundary around the text — the margin stage uses it to rebuild
    # clean margins that preserve the text's placement on the physical page.
    page_box = _detect_page_box(gray, box, warnings)

    return ToolResult(
        stage="crop", tool_name="tight_text_crop",
        params={"crop_box": box, "page_box": page_box, "image_size": [w, h],
                "column_x": column_x, "cut_ink": cut if paperish else 0},
        confidence=confidence, warnings=warnings,
    )


def _paint_foreign(image: np.ndarray, out: np.ndarray,
                   box: tuple[int, int, int, int]) -> np.ndarray:
    """Inpaint hand/scanner-bed remnants inside the crop.

    The mask is recomputed from the pre-crop image exactly as compute()
    builds it, so replays from stored params stay deterministic. Pieces
    that reach the crop-box centre or cover most of the box are left
    alone: a hand never reaches the middle of the page it is holding,
    but clipped artwork might.
    """
    left, top, right, bottom = box
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 \
        else image
    _, foreign, _ = _removal_mask(image, gray, _ink_mask(gray))
    if foreign is None:
        return out
    sub = foreign[top:bottom, left:right]
    if not sub.any():
        return out
    bh, bw = sub.shape
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(
        sub.astype(np.uint8), connectivity=8)
    cx, cy = bw // 2, bh // 2
    paint_ids = []
    for i in range(1, n):
        x, y, cw, ch, area = (int(stats[i, j]) for j in range(5))
        if area > _PAINT_MAX_AREA_FRAC * bh * bw:
            continue
        if x <= cx < x + cw and y <= cy < y + ch:
            continue
        paint_ids.append(i)
    if not paint_ids:
        return out
    paint = np.isin(lbl, paint_ids).astype(np.uint8)
    paint = cv2.dilate(paint, np.ones((_PAINT_DILATE_PX, _PAINT_DILATE_PX),
                                      np.uint8))
    # Inpaint only the region's bounding box — inpainting cost scales with
    # the image handed to it, not just the mask.
    ys, xs = np.nonzero(paint)
    pad = 4 * _PAINT_INPAINT_RADIUS
    y0, y1 = max(0, int(ys.min()) - pad), min(bh, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(bw, int(xs.max()) + 1 + pad)
    out = out.copy()
    roi = np.ascontiguousarray(out[y0:y1, x0:x1])
    out[y0:y1, x0:x1] = cv2.inpaint(roi, paint[y0:y1, x0:x1],
                                    _PAINT_INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return out


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    left, top, right, bottom = (int(v) for v in result["params"]["crop_box"])
    h, w = image.shape[:2]
    left, top = max(0, left), max(0, top)
    right, bottom = min(w, right), min(h, bottom)
    if right <= left or bottom <= top:
        return image
    out = image[top:bottom, left:right]
    return _paint_foreign(image, out, (left, top, right, bottom))


TOOL: ToolSpec = {
    "stage": "crop",
    "name": "tight_text_crop",
    "display_name": "Tight Text Crop",
    "about": "Cuts close to the print and leaves out hands, the scanner "
             "bed and the edges of the paper. The margins are made anew "
             "afterwards. The standard.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
