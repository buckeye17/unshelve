"""Callbacks: the screen of one page."""
from __future__ import annotations

import re

from dash import ALL, Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate

from agent import shelf
from callbacks.acting import BLOCK_CLICKS, EXPECTED, notice, pressed, redraw
from components import page as screen
from pipeline import edits
from pipeline.book.review import all_reasons, book_facts
from store import book as books
from store import issues


def _here(pathname: str) -> tuple[int, int]:
    match = re.fullmatch(r"/book/(\d+)/page/(\d+)/?", pathname or "")
    if not match:
        raise PreventUpdate
    return int(match[1]), int(match[2])


def _open(pathname: str) -> tuple[int, dict, int, dict]:
    number, position = _here(pathname)
    project = books.read_book(shelf.folder(number))
    return number, project, position, project["pages"][position - 1]


@callback(
    Output("page-figure", "children"),
    Output("view", "data"),
    Output({"type": "view", "of": ALL}, "aria-pressed"),
    Output("page-tools", "children", allow_duplicate=True),
    Input({"type": "view", "of": ALL}, "n_clicks"),
    State({"type": "view", "of": ALL}, "id"),
    State("url", "pathname"),
    prevent_initial_call=True,
)
def cb_view(n_clicks, ids, pathname):
    pressed(n_clicks)
    view = ctx.triggered_id["of"]
    number, project, position, page = _open(pathname)
    return screen.figure(number, project, position, view), view, \
        ["true" if i["of"] == view else "false" for i in ids], \
        screen.repairs(project, page)


@callback(
    Output("refresh", "data", allow_duplicate=True),
    Output("page-figure", "children", allow_duplicate=True),
    Output("page-tools", "children"),
    Output("crop-drawn", "data"),
    Output("notice", "children", allow_duplicate=True),
    Input({"type": "page-do", "what": ALL}, "n_clicks"),
    State("crop-drawn", "data"),
    State({"type": "angle", "of": ALL}, "value"),
    State("url", "pathname"),
    prevent_initial_call=True,
    running=BLOCK_CLICKS,
)
def cb_do(n_clicks, drawn, angles, pathname):
    pressed(n_clicks)
    what = ctx.triggered_id["what"]
    number, project, position, page = _open(pathname)
    try:
        if what == "crop":
            board, box = screen.crop_board(number, project, position)
            return no_update, board, screen.crop_tools(), box, no_update
        if what == "straighten":
            return no_update, screen.figure(
                number, project, position, screen.FINISHED), \
                screen.straighten_tools(page), no_update, no_update
        if what != "leave":
            _repair(project, page, what, drawn, (angles or [None])[0])
    except EXPECTED as exc:
        return *(no_update,) * 4, notice(f"Not done: {exc}", wrong=True)
    except Exception as exc:    # a step of the pipeline can't do it
        return *(no_update,) * 4, notice(
            f"This did not work on the page: {exc}", wrong=True)
    return redraw(), *(no_update,) * 4


def _repair(project: dict, page: dict, what: str, box, angle) -> None:
    folder, name = project["input_dir"], page["filename"]
    if what == "use-crop":
        # The tool that keeps exactly what is given
        edits.change_tool(folder, name, "crop", "manual_crop",
                          {"crop_box": box})
    elif what == "use-angle":
        if angle in (None, ""):
            raise edits.EditRefused("Enter how many degrees.")
        edits.set_values(folder, name, "deskew",
                         {"skew_angle_degrees": float(angle)})
    elif what == "quarter":
        turned = (((page.get("transforms") or {}).get("orientation") or {})
                  .get("params") or {}).get("rotation_degrees") or 0
        edits.set_values(folder, name, "orientation",
                         {"rotation_degrees": (turned + 90) % 360})
    elif what == "undo":
        edits.reset_page(folder, name)
    elif what == "blank":
        books.set_blank(folder, [name], not page.get("is_blank"))
    elif what == "leave-out":
        books.set_left_out(folder, name, not page.get("left_out"))
    elif what == "fine":
        books.set_reviewed(folder, name, all_reasons(
            page, book_facts(project["pages"])))


@callback(
    Output("refresh", "data", allow_duplicate=True),
    Output("notice", "children", allow_duplicate=True),
    Input("send-note", "n_clicks"),
    State("note", "value"),
    State("url", "pathname"),
    prevent_initial_call=True,
)
def cb_send_note(n_clicks, note, pathname):
    """The agent gets it as an issue that is left to it."""
    pressed(n_clicks)
    _, project, _, page = _open(pathname)
    note = (note or "").strip()
    if not note:
        return no_update, notice("Write what the agent is to do.", wrong=True)
    try:
        issue = issues.raise_issue(project["input_dir"], page["filename"],
                                   "page", f"The user wrote: {note}")
        issues.answer(project["input_dir"], issue["id"], issues.AGENT, note)
    except EXPECTED as exc:
        return no_update, notice(f"Not sent: {exc}", wrong=True)
    return redraw(), notice("Sent.")
