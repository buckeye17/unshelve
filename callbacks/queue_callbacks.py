"""Callbacks: the window of the queue. What it shows is the file that
agent.book_queue keeps; the work is done by a process of its own."""
from __future__ import annotations

import time

from dash import ALL, Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate

from agent import book_queue as queue
from agent import costs
from store.lock import BookBusy

_ERRORS = (queue.QueueError, costs.CostError, BookBusy, OSError)


# ── Showing it ────────────────────────────────────────────────────────────────

@callback(
    Output("queue-modal", "opened"),
    Output("queue-folders", "value"),
    Output("queue-month-limit", "value"),
    Input("btn-queue", "n_clicks"),
    State("store-project", "data"),
    State("queue-folders", "value"),
    prevent_initial_call=True,
)
def cb_open_queue(n_clicks, project, folders):
    """The open book is suggested, unless it is in the queue already."""
    if not n_clicks:
        raise PreventUpdate
    folder = (project or {}).get("input_dir")
    if folder and not folders:
        known = {queue.key(path) for book in queue.load()["books"]
                 for path in (book["source"], book["folder"]) if path}
        folders = "" if queue.key(folder) in known else folder
    return True, folders or "", costs.month_limit()


@callback(
    Output("btn-queue", "children"),
    Output("queue-head", "children"),
    Output("queue-list", "children"),
    Output("queue-month", "children"),
    Output("store-queue-shown", "data"),
    Input("interval-watch", "n_intervals"),
    Input("store-queue-touched", "data"),
    Input("queue-modal", "opened"),
    State("store-queue-shown", "data"),
)
def cb_render_queue(_tick, _touched, opened, shown):
    from components.queue_panel import button_label, make_head, make_list
    state = queue.load()
    label = button_label(state)
    if not opened:
        if shown == [label]:
            raise PreventUpdate
        return label, no_update, no_update, no_update, [label]
    head, books, month = make_head(state), make_list(state), _month()
    # Drawn anew only when something has changed, or a click could be lost
    now = [label, str(head), str(books), month]
    if shown == now:
        raise PreventUpdate
    return label, head, books, month, now


def _month() -> str:
    try:
        return f"${costs.spent_in_month():.2f} spent this month"
    except costs.CostError as exc:
        return str(exc)


# ── The form ──────────────────────────────────────────────────────────────────

_FORM = (("queue-export", "value"), ("queue-proofread", "checked"),
         ("queue-mix", "value"), ("queue-limit", "value"))


def _options(export, proofread, mix, limit, replace=False) -> dict:
    return {"export": [f for f in queue.FORMATS if f in (export or [])],
            "proofread": bool(proofread), "mix": mix,
            "limit": None if limit in (None, "") else float(limit),
            "replace": bool(replace)}


@callback(
    Output("queue-price", "children"),
    Input("queue-folders", "value"),
    *(Input(*field) for field in _FORM),
    prevent_initial_call=True,
)
def cb_price(folders, *form):
    """What the books would cost, before they are added."""
    from store.book import find_scans
    if not (folders or "").strip():
        return ""
    try:
        books = queue.find_books(folders)
        cost = queue.price(books, _options(*form))
    except _ERRORS as exc:
        return str(exc)
    scans = sum(len(find_scans(book)) for book in books)
    about = f"about ${cost:.2f}" if cost is not None else \
        "no estimate, as this model has not been measured"
    names = f" ({', '.join(book.name for book in books)})" \
        if len(books) > 1 else ""
    return (f"{len(books)} book{'s' * (len(books) != 1)}, {scans} scans: "
            f"{about}{names}")


@callback(
    Output("queue-folders", "value", allow_duplicate=True),
    Output("queue-error", "children"),
    Output("store-queue-touched", "data"),
    Input("btn-queue-add", "n_clicks"),
    State("queue-folders", "value"),
    *(State(*field) for field in _FORM),
    State("queue-replace", "checked"),
    prevent_initial_call=True,
)
def cb_add(n_clicks, folders, *form):
    if not n_clicks:
        raise PreventUpdate
    try:
        queue.add(queue.find_books(folders or ""), _options(*form))
    except _ERRORS as exc:
        return no_update, str(exc), no_update
    return "", "", time.time()


@callback(
    Output("notify-area", "children", allow_duplicate=True),
    Input("queue-month-limit", "value"),
    prevent_initial_call=True,
)
def cb_month_limit(value):
    from callbacks.project_callbacks import _toast
    limit = None if value in (None, "") else float(value)
    if limit == costs.month_limit():    # it was only shown
        raise PreventUpdate
    costs.set_month_limit(limit)
    return _toast("No limit per month." if limit is None else
                  f"Limit per month: ${limit:.2f}. It holds from the next "
                  f"book on.", "success")


# ── The books ─────────────────────────────────────────────────────────────────

@callback(
    Output("store-queue-touched", "data", allow_duplicate=True),
    Output("notify-area", "children", allow_duplicate=True),
    Input({"type": "queue-do", "what": ALL, "book": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def cb_do(n_clicks):
    if not any(n_clicks or []):
        raise PreventUpdate
    what, book = ctx.triggered_id["what"], ctx.triggered_id["book"]
    try:
        if what in ("start", "stop"):
            queue.switch(what == "start")
        elif what == "go-on":
            queue.go_on(book)
        else:
            queue.remove(book)
    except _ERRORS as exc:
        from callbacks.project_callbacks import _toast
        return no_update, _toast(str(exc), "error")
    return time.time(), no_update


@callback(
    Output("store-project",         "data",     allow_duplicate=True),
    Output("store-ui",              "data",     allow_duplicate=True),
    Output("open-dialog",           "style",    allow_duplicate=True),
    Output("notify-area",           "children", allow_duplicate=True),
    Output("store-loading",         "data",     allow_duplicate=True),
    Output("interval-thumb-poll",   "disabled", allow_duplicate=True),
    Output("store-pipeline-status", "data",     allow_duplicate=True),
    Output("store-accordion",       "data",     allow_duplicate=True),
    Output("queue-modal",           "opened",   allow_duplicate=True),
    Output("side-view",             "value"),
    Input({"type": "queue-open", "book": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def cb_open_book(n_clicks):
    """Open a book of the queue, at its first question if there is one."""
    if not any(n_clicks or []):
        raise PreventUpdate
    from callbacks.project_callbacks import _toast, load_book
    from store.issues import OPEN, unsettled
    book = next((b for b in queue.load()["books"]
                 if b["id"] == ctx.triggered_id["book"]), None)
    if book is None:
        raise PreventUpdate
    project, ui, *rest, error = load_book(book["folder"])
    if error:
        return *(no_update,) * 3, _toast(error, "error"), *(no_update,) * 6
    asked = next((i for i in unsettled(project) if i["state"] == OPEN), None)
    if asked:
        ui = {**ui, "issue": asked["id"], "selected_page_index": next(
            i for i, page in enumerate(project["pages"])
            if page["filename"] == asked["page"])}
    return project, ui, *rest, False, "issues" if asked else no_update
