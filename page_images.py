"""The pictures of pages that the web app shows, at addresses of their own: the
browser fetches and keeps them itself, and no callback has to carry them.

An address ends in ?s= and a stamp that changes with the picture, so the
browser may keep what it has."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from config import CACHE_DIR_NAME, images_dir
from store.cache import ImageCache

FINISHED, SCAN, CROPPING, SMALL = "finished", "scan", "cropping", "small"

_LONGEST = {SMALL: 460}     # pixels of the longer side; the others:
_LARGE = 1900
_KEEP = 24 * 3600           # seconds in the browser


def address(number: int, project: dict, page: dict, position: int,
            view: str) -> str:
    """*number* is the book's in agent.shelf, *position* the page's from 1."""
    return f"/picture/{number}/{position}/{view}?s={_stamp(project, page, view)}"


def line_address(number: int, issue: dict, project: dict, page: dict) -> str:
    return f"/picture/{number}/line/{issue['id']}" \
           f"?s={_stamp(project, page, FINISHED)}"


def _stamp(project: dict, page: dict, view: str) -> str:
    folder, name = Path(project["input_dir"]), page["filename"]
    path = images_dir(folder) / name if view == SCAN else \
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
    """The printed line that an issue is about between its neighbours, with a
    rule above and below it. None when it is not on the page any more."""
    from agent import pictures
    from store.book import find_page
    from store.issues import line_of, text_of
    text = text_of(project, issue["page"])
    at = line_of(issue, text)
    if at is None:
        return None
    image = pictures.page_image(project, find_page(project, issue["page"]),
                                pictures.FINISHED)[0].convert("RGB")
    boxes = np.array(text.boxes, dtype=float)
    _, top, _, bottom = boxes[at]
    high = bottom - top
    # As wide as the text, so that lines are always shown at the same size
    part = image.crop((
        max(0, int(boxes[:, 0].min() - high)), max(0, int(top - 2.2 * high)),
        min(image.width, int(boxes[:, 2].max() + high)),
        min(image.height, int(bottom + 2.2 * high))))
    draw, start = ImageDraw.Draw(part), max(0, int(top - 2.2 * high))
    thick = max(2, round(high / 14))
    for y in (top - start - high * .22, bottom - start + high * .22):
        draw.rectangle((0, round(y), part.width, round(y) + thick), fill=0)
    return part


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
