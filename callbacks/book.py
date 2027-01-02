"""Callbacks: the screen of one book."""
from __future__ import annotations

import re
from pathlib import Path

from dash import ALL, Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate

import runtime
from agent import book_queue as queue
from agent import preferences, shelf
from callbacks.acting import BLOCK_CLICKS, EXPECTED, notice, pressed, redraw
from components import book as screen
from components.books import KINDS
from store import changes
from store.book import read_book, set_details


def number_in(pathname: str) -> int:
    match = re.match(r"/book/(\d+)", pathname or "")
    if not match:
        raise PreventUpdate
    return int(match[1])


@callback(
    Output("refresh", "data", allow_duplicate=True),
    Output("again", "children"),
    Output("notice", "children", allow_duplicate=True),
    Input({"type": "book-do", "what": ALL}, "n_clicks"),
    State("url", "pathname"),
    prevent_initial_call=True,
)
def cb_do(n_clicks, pathname):
    pressed(n_clicks)
    folder = shelf.folder(number_in(pathname))
    what, book = ctx.triggered_id["what"], shelf.on_the_list(folder)
    try:
        if what == "ask-again":
            return no_update, screen.sure(read_book(folder), book), no_update
        if what in ("process", "process-all"):
            runtime.submit_pipeline(folder, only_new=what == "process")
        elif what == "stop":
            runtime.cancel_pipeline()
        elif what == "files":
            make_files(folder, book)
        elif what == "again":
            to_the_agent(folder, book)
            return redraw(), no_update, notice(
                "It is on the list." + ("" if queue.load()["on"] else
                                        " Start the agent on the first screen."))
    except EXPECTED as exc:
        return no_update, no_update, notice(str(exc), wrong=True)
    return redraw(), no_update, no_update


def to_the_agent(folder, book: dict | None) -> None:
    """Put the book on the list, to be made as it was before."""
    options = preferences.books()
    if book:
        options = {name: book[name] for name in options}
    queue.add([Path(book["source"] if book else folder)],
              {**options, "replace": True})


def make_files(folder, book: dict | None) -> None:
    """In the background: the files the book had before, or those the user
    wants of new books. Books from a network drive get them there too."""
    from agent.work_copy import send_back
    from exporters.run import export_book
    from exporters.types import ExportResult
    kinds = book["export"] if book else \
        list(shelf.files(folder)) or preferences.books()["export"]

    def write() -> ExportResult:
        made, warnings = [], []
        for kind in kinds:
            def report(text: str, name=KINDS[kind]) -> None:
                runtime.report_export_progress(f"{name}: {text}")
            report("Preparing it")
            result = export_book(folder, kind, preferences.files(kind), report)
            if result.path:
                made.append(result.path)
            if result.warning:
                warnings.append(result.warning)
        if book and queue.key(book["source"]) != queue.key(folder):
            send_back(made, queue.targets(book["source"], kinds), True)
        return ExportResult(made[0] if made else None,
                            " ".join(warnings) or None)
    if not runtime.poll_export().get("done", True):
        raise queue.QueueError("Files are being made already.")
    runtime.submit_export(write, folder=str(folder))


# ── What was changed ──────────────────────────────────────────────────────────

@callback(
    Output("changes", "children"),
    Output("changes-shown", "data"),
    Output({"type": "changes-of", "sort": ALL}, "aria-pressed"),
    Input({"type": "changes-of", "sort": ALL}, "n_clicks"),
    State({"type": "changes-of", "sort": ALL}, "id"),
    State("changes-shown", "data"),
    State("url", "pathname"),
    prevent_initial_call=True,
)
def cb_changes(n_clicks, ids, shown, pathname):
    pressed(n_clicks)
    if ctx.triggered_id["sort"] == "more":
        shown = {**shown, "most": shown["most"] + 5 * screen.MOST}
    else:
        shown = {"sort": ctx.triggered_id["sort"] or None, "most": screen.MOST}
    project = read_book(shelf.folder(number_in(pathname)))
    found = changes.found(project["input_dir"], project)
    return screen.list_changes(project, found, shown["sort"], shown["most"]), \
        shown, ["true" if i["sort"] == (shown["sort"] or "") else "false"
                for i in ids]


@callback(
    Output("refresh", "data", allow_duplicate=True),
    Output("notice", "children", allow_duplicate=True),
    Input({"type": "take-back", "key": ALL}, "n_clicks"),
    State("url", "pathname"),
    prevent_initial_call=True,
    running=BLOCK_CLICKS,
)
def cb_take_back(n_clicks, pathname):
    pressed(n_clicks)
    folder = shelf.folder(number_in(pathname))
    try:
        changes.take_back(folder, ctx.triggered_id["key"])
    except EXPECTED as exc:
        return no_update, notice(f"Not taken back: {exc}", wrong=True)
    return redraw(), notice("Taken back.")


# ── What the book is called ───────────────────────────────────────────────────

@callback(
    Output("details", "hidden"),
    Input("details-open", "n_clicks"),
    State("details", "hidden"),
    prevent_initial_call=True,
)
def cb_open_details(n_clicks, hidden):
    pressed(n_clicks)
    return not hidden


@callback(
    Output("refresh", "data", allow_duplicate=True),
    Output("notice", "children", allow_duplicate=True),
    Input("details-keep", "n_clicks"),
    State({"type": "detail", "name": ALL}, "value"),
    State({"type": "detail", "name": ALL}, "id"),
    State("url", "pathname"),
    prevent_initial_call=True,
)
def cb_keep_details(n_clicks, values, ids, pathname):
    pressed(n_clicks)
    try:
        set_details(shelf.folder(number_in(pathname)), **{
            i["name"]: value or "" for i, value in zip(ids, values)})
    except EXPECTED as exc:
        return no_update, notice(f"Not saved: {exc}", wrong=True)
    return redraw(), no_update
