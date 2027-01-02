"""The screen of one page: how it came out, what was changed on it, and the
few repairs that a person makes faster than an agent."""
from __future__ import annotations

from dash import dcc, html
import dash_mantine_components as dmc

import page_images
from agent import book_queue as queue
from agent import shelf
from components.ui import (heading, key, keys, link, marked, quiet, scale,
                           see_follow_ups, sheet, soft, title)
from pipeline.book.corrections import word_changes
from pipeline.book.review import book_facts, open_reasons
from store import changes
from store.book import BookError, read_book
from store.issues import OPEN, WITH_AGENT, text_of
from store.project import page_overrides

FINISHED, SCAN, TEXT = page_images.FINISHED, page_images.SCAN, "text"
VIEWS = {FINISHED: "Finished page", SCAN: "Scan", TEXT: "Text"}


def make(number: int, position: int, view: str = FINISHED):
    project = read_book(shelf.folder(number))
    pages = project["pages"]
    if not 0 < position <= len(pages):
        raise BookError(f"This book has {len(pages)} pages.")
    page = pages[position - 1]
    here = f"/book/{number}/page/"
    asked = [i for i in project["issues"] if i["state"] == OPEN]
    return html.Div([
        dcc.Store(id="crop-drawn"),
        scale(len(pages), f"Page {position} of {len(pages)}", here=position,
              asked=[_place(pages, i["page"]) for i in asked], href=here),
        html.Div([
            html.Figure([
                html.Div(figure(number, project, position, view),
                         id="page-figure"),
                html.Div([quiet(name, {"type": "view", "of": of},
                                pressed=of == view)
                          for of, name in VIEWS.items()], className="choices",
                         role="group", id="page-views",
                         **{"aria-label": "View"})], className="paper"),
            sheet(_about(number, project, page, position, here, asked),
                  f"Page {position}", className="about"),
        ], className="beside middle")], className="screen")


def _place(pages: list[dict], filename: str) -> int:
    return next(i for i, p in enumerate(pages, 1) if p["filename"] == filename)


# ── The picture ───────────────────────────────────────────────────────────────

def figure(number: int, project: dict, position: int, view: str):
    page = project["pages"][position - 1]
    if view == TEXT:
        return html.Div(_text(project, page), className="page-text")
    return html.Img(
        src=page_images.address(number, project, page, position, view),
        alt=f"{VIEWS[view]} {position}", className="page-picture")


def _text(project: dict, page: dict) -> list:
    try:
        text = text_of(project, page["filename"])
    except (OSError, KeyError, ValueError):
        text = None
    if text is None:
        return [soft("The text of this page has not been read yet.")]
    if not text.lines:
        return [soft("There are no words on this page.")]
    return [html.P(marked(word_changes(raw, line)[1])
                   if raw != line else line)
            for raw, line in zip(text.raw, text.lines) if line]


def crop_board(number: int, project: dict, position: int) -> tuple:
    """The page as the crop step gets it, with the frame to be drawn
    (assets/crop.js), and the box that is there now. Raises NoPicture."""
    page = project["pages"][position - 1]
    image = page_images.page_picture(project, page, page_images.CROPPING)
    wide, high = image.size
    params = ((page.get("transforms") or {}).get("crop") or {}).get("params")
    left, top, right, bottom = box = [round(v) for v in (params or {}).get(
        "crop_box") or (0, 0, wide, high)]
    frame = {"left": f"{left / wide:.4%}", "top": f"{top / high:.4%}",
             "width": f"{(right - left) / wide:.4%}",
             "height": f"{(bottom - top) / high:.4%}"}
    return html.Div([
        html.Img(src=page_images.address(number, project, page, position,
                                         page_images.CROPPING),
                 alt=f"Page {position} before it is cropped",
                 className="page-picture", draggable="false"),
        html.Div([html.I(className=f"corner {at}") for at in
                  ("nw", "ne", "sw", "se")], className="frame", style=frame),
    ], className="crop-board", **{"data-wide": str(wide),
                                  "data-high": str(high)}), box


# ── Beside it ─────────────────────────────────────────────────────────────────

def _about(number, project, page, position, here, asked) -> list:
    pages, name = project["pages"], page["filename"]
    questions = sum(i["page"] == name for i in asked)
    return [
        html.Div([heading(f"Page {position}"), html.Div([
            key("<", "Previous", href=f"{here}{position - 1}", **{
                "data-key": "ArrowLeft", "aria-label": "Previous page"})
            if position > 1 else None,
            key(">", "Next", href=f"{here}{position + 1}", **{
                "data-key": "ArrowRight", "aria-label": "Next page"})
            if position < len(pages) else None], className="turn")],
            className="spread"),
        html.P(link(shelf.title_of(project), f"/book/{number}")),
        html.P(html.Mark("There is a question about this page.")
               if questions == 1 else
               html.Mark(f"There are {questions} questions about this page."))
        if questions else None,
        *(soft(f"Flagged for follow-up{': ' * bool(note)}{note}")
          for note in dict.fromkeys(i["follow_up"] for i in asked
                                    if i["page"] == name) if note is not None),
        *_state(project, page),
        *_done_here(project, page),
        title("Repair it yourself"),
        html.Div(repairs(project, page), id="page-tools"),
        *_note(project, page),
        keys(key("Q", "Back to the questions",
                 href=f"/book/{number}/questions")
             if any(i["follow_up"] is None for i in asked) else None,
             see_follow_ups(number, "U")
             if any(i["follow_up"] is not None for i in asked) else None)
        if asked else None,
    ]


def _state(project: dict, page: dict) -> list:
    if page.get("left_out"):
        return [html.P("This page is left out of the book.")]
    if page.get("is_blank"):
        return [html.P("This page is marked as blank and comes out white.")]
    reasons = open_reasons(page, book_facts(project["pages"]))
    if not reasons:
        return []
    return [html.P(f"unshelve is not sure about it: {', '.join(reasons)}."),
            keys(_do("K", "Fine as it is", "fine"))]


def _done_here(project: dict, page: dict) -> list:
    found = [c for c in changes.found(project["input_dir"], project)
             if c.page == page["filename"]]
    if not found:
        return []
    from components.book import what_changed
    return [title("What was changed on it"), html.Ul([html.Li([
        html.Div([html.Div(what_changed(c)),
                  html.Div(c.why, className="soft small") if c.why else None]),
        quiet("Undo", {"type": "take-back", "key": c.key})])
        for c in found], className="settled done-here")]


def _do(cap: str, label: str, what: str, main: bool = False, **more):
    return key(cap, label, {"type": "page-do", "what": what}, main=main,
               **more)


def repairs(project: dict, page: dict) -> list:
    blank, out = page.get("is_blank"), page.get("left_out")
    plain = not blank and not out
    return [keys(
        _do("C", "Crop by hand", "crop") if plain else None,
        _do("T", "Straighten", "straighten") if plain else None,
        None if out else _do("B", "Mark as not blank" if blank else
                             "Mark as blank", "blank"),
        _do("X", "Put back in the book" if out else
            "Leave out of the book", "leave-out"),
        _do("Z", "Undo my repairs", "undo")
        if plain and page_overrides(page.get("transforms")) else None)]


def crop_tools() -> list:
    return [soft("Drag the frame or its corners, or draw a new one."),
            keys(_do("Enter", "Use this crop", "use-crop", main=True),
                 _do("L", "Cancel", "leave"))]


def straighten_tools(page: dict) -> list:
    done = page.get("transforms") or {}
    angle = ((done.get("deskew") or {}).get("params") or {}).get(
        "skew_angle_degrees") or 0
    return [
        dmc.NumberInput(id={"type": "angle", "of": "page"},
                        value=round(angle, 1), min=-20, max=20, step=0.1,
                        decimalScale=1, label="Degrees to the left",
                        **{"data-enter": ".use-angle"}),
        soft("Above 0 the page is turned to the left, below 0 to the right."),
        keys(_do("Enter", "Turn it by this much", "use-angle", main=True,
                 className="use-angle"),
             _do("R", "Turn a quarter to the right", "quarter"),
             _do("L", "Cancel", "leave"))]


def _note(project: dict, page: dict) -> list:
    left = [i for i in project["issues"] if i["page"] == page["filename"]
            and i["state"] == WITH_AGENT]
    book = shelf.on_the_list(project["input_dir"])
    waits = [html.P(f"For the agent: {i['note'] or i['saw']}") for i in left]
    if left and (book is None or book["state"] == queue.DONE):
        waits.append(soft("It sees to it when the book is on the list again."))
    return [
        dmc.Textarea(id="note", label="Or tell the agent", minRows=2,
                     autosize=True, maxRows=8,
                     placeholder="For example: keep the handwriting in the "
                                 "margin", **{"data-enter": "#send-note"}),
        keys(key("Enter", "Send to the agent", "send-note", **{"data-key": ""})),
        *waits]
