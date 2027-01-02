"""Callbacks: the screen with all books. What it shows is the file that
agent.book_queue keeps; the work is done by a process of its own."""
from __future__ import annotations

from pathlib import Path

from dash import ALL, Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate

from agent import book_queue as queue
from agent import new_scans, preferences, shelf
from callbacks.acting import EXPECTED, notice, pressed, redraw
from components import books as screen
from config import CLOSE_UPS_SUBDIR, RESCANS_SUBDIR


@callback(
    Output("books-need", "children"),
    Output("books-work", "children"),
    Output("books-done", "children"),
    Output("books-shown", "data"),
    Input("tick", "n_intervals"),
    Input("books-again", "data"),
    State("books-shown", "data"),
)
def cb_books(_tick, _again, shown):
    state = queue.load()
    parts = [screen.make_need(state), screen.make_work(state),
             screen.make_done(state)]
    # Drawn anew only where something has changed, or a click could be lost.
    # As text: a browser rounds numbers as large as these
    now = [str(hash(str(part))) for part in parts]
    before = shown or [None] * 3
    if now == before:
        raise PreventUpdate
    return *(part if a != b else no_update
             for part, a, b in zip(parts, now, before)), now


@callback(
    Output("books-again", "data"),
    Output("notice", "children", allow_duplicate=True),
    Input({"type": "list-do", "what": ALL, "book": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def cb_do(n_clicks):
    pressed(n_clicks)
    what, book = ctx.triggered_id["what"], ctx.triggered_id["book"]
    try:
        if what in ("start", "stop"):
            queue.switch(what == "start")
        elif what == "go-on":
            queue.go_on(book)
        elif what == "put-away":
            shelf.put_away(book)
        else:
            queue.remove(book)
    except EXPECTED as exc:
        return no_update, notice(str(exc), wrong=True)
    return redraw(), no_update


# For what the user adds to the scans
_FOLDERS = {"rescans": RESCANS_SUBDIR, "close-ups": CLOSE_UPS_SUBDIR}


@callback(
    Output("notice", "children", allow_duplicate=True),
    Input({"type": "open-file", "book": ALL, "kind": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def cb_open_file(n_clicks):
    pressed(n_clicks)
    wanted = ctx.triggered_id
    try:
        folder = shelf.folder(wanted["book"])
        path = Path(folder) if wanted["kind"] == "folder" else \
            new_scans.folder_of(folder, _FOLDERS[wanted["kind"]]) \
            if wanted["kind"] in _FOLDERS else \
            shelf.files(folder)[wanted["kind"]]
        show(path)
    except (KeyError, *EXPECTED):
        return notice("The file is not there any more, or no program on this "
                      "computer opens it.", wrong=True)
    return no_update


def show(path: Path) -> None:
    """Open a file or folder in the program that this computer uses for it."""
    import os
    import subprocess
    import sys
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open",
                          str(path)])


# ── Adding some ───────────────────────────────────────────────────────────────

_OPTIONS = (("add-export", "value"), ("add-proofread", "checked"),
            ("add-mix", "value"), ("add-limit", "value"))


def options_of(export, proofread, mix, limit) -> dict:
    return {"export": [kind for kind in queue.FORMATS if kind in (export or [])],
            "proofread": bool(proofread), "mix": mix,
            "limit": None if limit in (None, "") else float(limit)}


@callback(
    Output("add-options", "hidden"),
    Output("add-change", "aria-expanded"),
    Output("add-change", "children"),
    Input("add-change", "n_clicks"),
    prevent_initial_call=True,
)
def cb_options(n_clicks):
    shown = bool((n_clicks or 0) % 2)
    return not shown, "true" if shown else "false", \
        "Close options" if shown else "Change options"


@callback(
    Output("add-says", "children"),
    Input("add-folders", "value"),
    *(Input(*field) for field in _OPTIONS),
)
def cb_says(folders, *form):
    """What will be done and what it costs, before the books are added."""
    options = options_of(*form)
    if ctx.triggered_id and ctx.triggered_id != "add-folders":
        preferences.set_books(options)
    try:
        return screen.add_says(folders, options)
    except EXPECTED as exc:
        return str(exc)


@callback(
    Output("add-folders", "value"),
    Output("add-problem", "children"),
    Output("books-again", "data", allow_duplicate=True),
    Input("add-to-list", "n_clicks"),
    State("add-folders", "value"),
    *(State(*field) for field in _OPTIONS),
    State("add-replace", "checked"),
    prevent_initial_call=True,
)
def cb_add(n_clicks, folders, *form):
    pressed(n_clicks)
    *form, replace = form
    try:
        before = queue.load()
        queue.add(queue.find_books(folders or ""),
                  {**options_of(*form), "replace": bool(replace)})
        # The work begins, unless the user has stopped it: then other books
        # are in line, and the button to start is beside them
        if not before["on"] and not any(b["state"] == queue.WAITING
                                        for b in before["books"]):
            queue.switch(True)
    except EXPECTED as exc:
        return no_update, notice(str(exc), wrong=True), no_update
    return "", [], redraw()


@callback(
    Output("url", "pathname"),
    Output("add-problem", "children", allow_duplicate=True),
    Input("add-open", "n_clicks"),
    State("add-folders", "value"),
    prevent_initial_call=True,
)
def cb_open(n_clicks, folders):
    """Look at a book without the agent."""
    pressed(n_clicks)
    from store.book import open_book
    try:
        books = queue.find_books(folders or "")
        if len(books) > 1:
            raise queue.QueueError(f"There are {len(books)} books in this "
                                   f"folder. Enter the folder of one.")
        notices: list[str] = []
        folder = open_book(books[0], notices)["input_dir"]
        number = shelf.number(folder) if shelf.on_the_list(folder) else \
            shelf.open_by_hand(folder)
    except EXPECTED as exc:
        return no_update, notice(str(exc), wrong=True)
    return f"/book/{number}", no_update
