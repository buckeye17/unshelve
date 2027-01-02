"""Pictures of pages for a model to look at.

Models see an image scaled down and can't tell by how much, so every picture
of a page has a ruler along its top and left side, in pixels of the full
image. Crop boxes and regions are given in the same pixels."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import CACHE_DIR_NAME, scan_path
from store.cache import ImageCache

SCAN, FINISHED, BEFORE_CROP = "scan", "finished", "before_crop"

_RULER = 34             # width of the ruler, in pixels of the picture
_TICK_GAP = 90          # fewest pixels between two numbers on it
_BOX_COLOUR = (220, 30, 30)
_TRIAL_COLOUR = (20, 90, 235)
_FRAME = 3              # width of the frame around the crop box
_SHEET_COLUMNS = 4
_CELL = (380, 540)
_WORD_GAP = 1.0         # widest space within a line, in heights of the line
_LINE_WIDTH = 1560      # of the picture of a single line; wider ones are
                        # scaled down by the models anyway


class NoPicture(Exception):
    """There is no such picture of the page. The text is for the agent."""


def picture(project: dict, page: dict, view: str, region: list[int] | None,
            size: int) -> tuple[bytes, str]:
    """(JPEG, what it shows). *region* is [left, top, right, bottom]; the
    picture's longest side is at most *size* pixels."""
    image, shows = page_image(project, page, view)
    w, h = image.size
    left, top, right, bottom = region or (0, 0, w, h)
    left, top = max(0, left), max(0, top)
    right, bottom = min(w, right), min(h, bottom)
    if right - left < 2 or bottom - top < 2:
        raise NoPicture(f"The region is outside the image, which is {w} x {h} "
                        f"pixels. Give left, top, right, bottom.")
    part = image.crop((left, top, right, bottom)).convert("RGB")
    scale = min(1.0, (size - _RULER) / max(part.size))
    part = part.resize([max(1, round(side * scale)) for side in part.size],
                       Image.LANCZOS)
    box = _crop_box(page) if view == BEFORE_CROP else None
    if box:
        _frame(part, box, left, top, scale)
        shows += f"; the red frame is the crop box {[int(v) for v in box]}"
    if region:
        shows += f", region {[left, top, right, bottom]}"
    return _jpeg(_with_rulers(part, left, top, scale)), \
        f"{shows}. The full image is {w} x {h} pixels; the rulers count them."


def _crop_box(page: dict) -> list | None:
    crop = (page.get("transforms") or {}).get("crop") or {}
    return (crop.get("params") or {}).get("crop_box")


def _frame(part: Image.Image, box: list, left: int, top: int,
           scale: float, colour: tuple = _BOX_COLOUR) -> None:
    """Around the box rather than on its edge, where it would hide whether a
    letter is cut off."""
    x0, y0, x1, y1 = (round((v - o) * scale)
                      for v, o in zip(box, (left, top) * 2))
    ImageDraw.Draw(part).rectangle(
        (x0 - _FRAME, y0 - _FRAME, x1 + _FRAME - 1, y1 + _FRAME - 1),
        outline=colour, width=_FRAME)


def line_picture(project: dict, page: dict, box) -> bytes:
    """One printed line of the finished page as a JPEG, with a little of what
    is around it. *box* is where the text recognition found the line."""
    image = page_image(project, page, FINISHED)[0].convert("L")
    left, top, right, bottom = as_far_as_print(image, box)
    high = max(1, bottom - top)
    part = image.crop((
        max(0, left - high // 2), max(0, top - high // 3),
        min(image.width, right + high // 2),
        min(image.height, bottom + high // 3)))
    part.thumbnail((_LINE_WIDTH, _LINE_WIDTH), Image.LANCZOS)
    return _jpeg(part)


def as_far_as_print(image: Image.Image, box) -> tuple[int, int, int, int]:
    """The box of a line on a gray *image*. It can end too early where the
    text recognition could not read a word, so it goes on as far as the print
    does."""
    left, top, right, bottom = (round(v) for v in box)
    high = max(1, bottom - top)
    ink = np.flatnonzero((np.array(image)[max(0, top):bottom] < 128).any(axis=0))
    for x in ink[ink >= right]:
        if x - right > _WORD_GAP * high:
            break
        right = int(x) + 1
    for x in ink[ink < left][::-1]:
        if left - x > _WORD_GAP * high:
            break
        left = int(x)
    return left, top, right, bottom


def sheet(project: dict, pages: list[tuple[int, dict, str]],
          view: str) -> bytes:
    """Pages side by side, as (position from 1, page, caption)."""
    cell_w, cell_h = _CELL
    rows = -(-len(pages) // _SHEET_COLUMNS)
    out = Image.new("RGB", (min(len(pages), _SHEET_COLUMNS) * cell_w,
                            rows * cell_h), (90, 90, 90))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(18)
    for k, (position, page, caption) in enumerate(pages):
        x, y = k % _SHEET_COLUMNS * cell_w, k // _SHEET_COLUMNS * cell_h
        image = _small(project, page, view, (cell_w - 10, cell_h - 32))
        if image is None:
            caption += ", no picture"
        else:
            out.paste(image, (x + 5, y + 27))
        draw.text((x + 6, y + 3), f"p.{position}  {caption}", font=font,
                  fill=(255, 255, 140))
    return _jpeg(out)


# ── Pages that were only tried (pipeline.trial) ───────────────────────────────

# The room for one picture where so many pages, or fewer, are shown together
_TRIED_CELLS = {1: (1150, 1650), 2: (680, 980), 4: (620, 900), 6: (460, 660)}
_TRIED_SMALL = (310, 450)
MOST_COMPARED = 6           # pages in one comparison


def tried_size(pages: int) -> tuple[int, int]:
    return next((cell for most, cell in _TRIED_CELLS.items()
                 if pages <= most), _TRIED_SMALL)


def tried_sheet(tried: list[tuple[int, object]]) -> bytes:
    """Every page twice: what the crop step gets with the crop box in red, and
    the finished page. *tried*: (position from 1, trial.Tried)."""
    cell = tried_size(len(tried))
    tiles = []
    for position, page in tried:
        if page.now.uncropped is not None:
            tiles.append((f"p.{position}  before the crop",
                          _boxed(page.now.uncropped, page.scale,
                                 (page.now.crop_box, _BOX_COLOUR))))
        tiles.append((f"p.{position}  finished",
                      Image.fromarray(page.now.finished)))
    return _tiles(tiles, cell, 2 if len(tried) == 1 else
                  4 if len(tried) <= 6 else 8)


def comparison(tried: list[tuple[int, object]], step: str) -> bytes:
    """What the trial changes on these pages. For the crop: both boxes on the
    page. Otherwise now and trial side by side, as a close-up of the greatest
    difference where the pages have the same size."""
    cell = tried_size(len(tried))
    tiles, close = [], False
    for position, page in tried:
        if step == "crop" and page.now.uncropped is not None:
            tiles.append((f"p.{position}", _boxed(
                page.now.uncropped, page.scale,
                (page.now.crop_box, _BOX_COLOUR),
                (page.trial.crop_box, _TRIAL_COLOUR))))
            continue
        close = close or page.close is not None
        for name, image in zip(("now", "trial"), page.close or (
                page.now.finished, page.trial.finished)):
            tiles.append((f"p.{position}  {name}", Image.fromarray(image)))
    if close:
        cell = (570, 420) if len(tried) > 1 else (760, 560)
    return _tiles(tiles, cell, 4 if len(tiles) > 2 else len(tiles))


def _boxed(image: np.ndarray, scale: float, *boxes) -> Image.Image:
    out = Image.fromarray(image).convert("RGB")
    for box, colour in boxes:
        if box:
            _frame(out, box, 0, 0, scale, colour)
    return out


def _tiles(tiles: list[tuple[str, Image.Image]], cell: tuple[int, int],
           columns: int) -> bytes:
    """Pictures with their captions, side by side."""
    cell_w, cell_h = cell[0] + 10, cell[1] + 32
    out = Image.new("RGB", (min(len(tiles), columns) * cell_w,
                            -(-len(tiles) // columns) * cell_h), (90, 90, 90))
    draw, font = ImageDraw.Draw(out), ImageFont.load_default(18)
    for k, (caption, image) in enumerate(tiles):
        x, y = k % columns * cell_w, k // columns * cell_h
        image = image.convert("RGB")
        image.thumbnail(cell, Image.LANCZOS)
        out.paste(image, (x + 5, y + 27))
        draw.text((x + 6, y + 3), caption, font=font, fill=(255, 255, 140))
    return _jpeg(out)


def _small(project: dict, page: dict, view: str,
           room: tuple[int, int]) -> Image.Image | None:
    if view == FINISHED and page.get("is_blank"):   # white, as it comes out
        return Image.new("RGB", (room[1] * 2 // 3, room[1]), (255, 255, 255))
    try:
        full = page_image(project, page, view)[0]
    except NoPicture:
        return None
    image = full.convert("RGB")
    image.thumbnail(room, Image.LANCZOS)
    if view == BEFORE_CROP and _crop_box(page):
        _frame(image, _crop_box(page), 0, 0, image.width / full.width)
    return image


def page_image(project: dict, page: dict, view: str) -> tuple[Image.Image, str]:
    input_dir, filename = Path(project["input_dir"]), page["filename"]
    configs = [c["stage"] for c in project["stage_configs"]
               if c.get("enabled", True) and c["stage"] != "ocr"]
    if view == BEFORE_CROP:
        earlier = configs[:configs.index("crop")] if "crop" in configs else []
        shows = "The page as the crop step gets it"
        # A step that failed passed on what it got
        done = page.get("transforms") or {}
        view = next((stage for stage in reversed(earlier)
                     if (done.get(stage) or {}).get("params")), SCAN)
    else:
        shows = {SCAN: "The scan as it is",
                 FINISHED: "The finished page"}.get(
                     view, f"The page after the step {view}")
    if view == SCAN:
        path = scan_path(input_dir, filename)
    elif view == FINISHED:
        if page.get("is_blank"):
            raise NoPicture("The page is marked as blank and comes out empty. "
                            "Look at the scan instead.")
        path = ImageCache(input_dir / CACHE_DIR_NAME).processed_path(filename)
    elif view in configs:
        from pipeline.runner import ensure_stage_image
        path = ensure_stage_image(input_dir, filename, project["stage_configs"],
                                  page.get("transforms"), view)
    else:
        raise NoPicture(f"There is no view {view}. Use {SCAN}, {FINISHED}, "
                        f"{BEFORE_CROP} or a step: {', '.join(configs)}.")
    if path is None or not path.exists():
        raise NoPicture("There is no such image of this page: it has not been "
                        "processed, or the step did not run on it.")
    with Image.open(path) as image:
        image.load()
        return image, shows


def _with_rulers(part: Image.Image, left: int, top: int,
                 scale: float) -> Image.Image:
    out = Image.new("RGB", (part.width + _RULER, part.height + _RULER),
                    (255, 255, 255))
    out.paste(part, (_RULER, _RULER))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(12)
    step = next(s for s in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10**9)
                if s * scale >= _TICK_GAP or s == 10**9)
    for start, length, along_x in ((left, part.width, True),
                                   (top, part.height, False)):
        value = -(-start // step) * step
        while (at := round((value - start) * scale)) < length:
            at += _RULER
            if along_x:
                draw.line((at, _RULER - 8, at, _RULER), (0, 0, 0))
                draw.text((at + 2, 6), str(value), font=font, fill=(0, 0, 0))
            else:
                draw.line((_RULER - 8, at, _RULER, at), (0, 0, 0))
                draw.text((1, at + 1), str(value), font=font, fill=(0, 0, 0))
            value += step
    return out


def _jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()
