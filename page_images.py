"""The pictures of pages that the web app shows, at addresses of their own: the
browser fetches and keeps them itself, and no callback has to carry them.

An address ends in ?s= and a stamp that changes with the picture, so the
browser may keep what it has."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from config import CACHE_DIR_NAME, scan_path
from store.cache import ImageCache

FINISHED, SCAN, CROPPING, SMALL = "finished", "scan", "cropping", "small"

_LONGEST = {SMALL: 460}     # pixels of the longer side; the others:
_LARGE = 1900
_KEEP = 24 * 3600           # seconds in the browser
_HIGHLIGHTER = (255, 236, 90)   # what white paper turns into; ink stays black


def address(number: int, project: dict, page: dict, position: int,
            view: str) -> str:
    """*number* is the book's in agent.shelf, *position* the page's from 1."""
    return f"/picture/{number}/{position}/{view}?s={_stamp(project, page, view)}"


def line_address(number: int, issue: dict, project: dict, page: dict) -> str:
    return f"/picture/{number}/line/{issue['id']}" \
           f"?s={_stamp(project, page, FINISHED)}" \
           f"-{bytes(_HIGHLIGHTER).hex()}"


def close_up_address(number: int, issue: dict) -> str:
    return f"/picture/{number}/close-up/{issue['id']}" \
           f"?s={issue['close_up']['taken']}"


def _stamp(project: dict, page: dict, view: str) -> str:
    folder, name = Path(project["input_dir"]), page["filename"]
    path = scan_path(folder, name) if view == SCAN else \
        ImageCache(folder / CACHE_DIR_NAME).processed_path(name)
    try:
        stamp = f"{path.stat().st_mtime_ns:x}"
    except OSError:
        stamp = "0"
    return stamp + "b" * bool(page.get("is_blank"))


def page_picture(project: dict, page: dict, view: str) -> Image.Image:
    """Raises agent.pictures.NoPicture."""
    from agent import pictures
    if view in (FINISHED, SMALL) and page.get("is_blank"):
        from pipeline.book.blank_pages import blank_canvas
        return Image.fromarray(blank_canvas(project["pages"]))
    if view == SMALL:
        try:
            return pictures.page_image(project, page, pictures.FINISHED)[0]
        except pictures.NoPicture:
            return pictures.page_image(project, page, pictures.SCAN)[0]
    return pictures.page_image(project, page, {
        FINISHED: pictures.FINISHED, SCAN: pictures.SCAN,
        CROPPING: pictures.BEFORE_CROP}[view])[0]


def line_picture(project: dict, issue: dict) -> Image.Image | None:
    """The printed line that an issue is about between its neighbours, marked
    as with a yellow highlighter. None when it is not on the page any more."""
    from agent import pictures
    from pipeline.book.corrections import printed_lines
    from store.book import find_page
    from store.issues import line_of, text_of
    text = text_of(project, issue["page"])
    at = line_of(issue, text)
    if at is None:
        return None
    image = pictures.page_image(project, find_page(project, issue["page"]),
                                pictures.FINISHED)[0].convert("RGB")
    boxes = np.array(text.boxes, dtype=float)
    left, top, right, bottom = pictures.as_far_as_print(
        image.convert("L"), boxes[at])
    high = bottom - top
    words = [w["bbox"] for w in printed_lines(text.ocr["words"])[at]]
    ink = Image.new("RGB", image.size, "white")
    ImageDraw.Draw(ink).polygon(_along(words, left, right), _HIGHLIGHTER)
    image = ImageChops.multiply(image, ink)
    # As wide as the text, so that lines are always shown at the same size
    return image.crop((
        max(0, int(boxes[:, 0].min() - high)), max(0, int(top - 2.2 * high)),
        min(image.width, int(boxes[:, 2].max() + high)),
        min(image.height, int(bottom + 2.2 * high))))


def _along(words: list, left: int, right: int) -> list[tuple[float, float]]:
    """The corners of a stroke over the *words* of a line, from *left* to
    *right*. A line can slant or bend with the paper, where an upright box
    would take in its neighbours."""
    boxes = np.array(words, dtype=float)
    high = boxes[:, 3] - boxes[:, 1]
    usual = np.median(high)
    # Not by a large first letter, which reaches into the next line
    boxes = boxes[high <= 1.5 * usual]
    middle, wide = (boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 2] - boxes[:, 0]
    bend = np.polynomial.Polynomial.fit(
        middle, (boxes[:, 1] + boxes[:, 3]) / 2,
        min(2 if len(boxes) > 5 else 1, len(boxes) - 1),
        w=np.sqrt(np.maximum(wide, 1)))
    across = np.linspace(left - usual * .25, right + usual * .25, 30)
    # Not beyond the words, where a bend would run away
    at, half = bend(across.clip(middle.min(), middle.max())), usual * .58
    return [*zip(across, at - half), *zip(across[::-1], at[::-1] + half)]


def register(server) -> None:
    from flask import abort, send_file

    from agent import shelf
    from agent.pictures import NoPicture
    from store.book import BookError, read_book
    from store.issues import find_issue

    def send(image: Image.Image, longest: int):
        image = image.convert("RGB")
        image.thumbnail((longest, longest), Image.LANCZOS)
        out = io.BytesIO()
        image.save(out, "JPEG", quality=85)
        out.seek(0)
        return send_file(out, mimetype="image/jpeg", max_age=_KEEP)

    @server.route("/picture/<int:number>/<int:position>/<view>")
    def page_route(number: int, position: int, view: str):
        try:
            project = read_book(shelf.folder(number))
            page = project["pages"][position - 1] if position else abort(404)
            return send(page_picture(project, page, view),
                        _LONGEST.get(view, _LARGE))
        except (BookError, NoPicture, OSError, IndexError, KeyError):
            abort(404)

    @server.route("/picture/<int:number>/line/<int:issue>")
    def line_route(number: int, issue: int):
        try:
            project = read_book(shelf.folder(number))
            image = line_picture(project, find_issue(project, issue))
        except (BookError, NoPicture, OSError):
            image = None
        return abort(404) if image is None else send(image, _LARGE)

    @server.route("/picture/<int:number>/close-up/<int:issue>")
    def close_up_route(number: int, issue: int):
        from agent import close_ups
        try:
            folder = shelf.folder(number)
            photo = close_ups.photo_of(
                folder, find_issue(read_book(folder), issue))
            image = photo and close_ups.open_photo(photo)
        except (BookError, OSError):
            image = None
        return send(image, _LARGE) if image else abort(404)
