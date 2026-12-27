"""Callbacks: what happens outside the browser while a book is open.

An agent or the command line can change the open book, and a commit can change
unshelve itself. The app looks every few seconds: the first is shown at once,
the second needs a restart, which the status bar says."""
from __future__ import annotations

from dash import callback, Output, Input, State, no_update
from dash.exceptions import PreventUpdate

# version.source_stamp() of the code this server loaded; set by app.py
started_with: int | None = None


@callback(
    Output("store-outside-changes", "data"),
    Output("status-outdated", "children"),
    Input("interval-watch", "n_intervals"),
    State("store-outside-changes", "data"),
    State("store-pipeline-status", "data"),
    State("status-outdated", "children"),
    prevent_initial_call=True,
)
def cb_watch(_, shown, pipeline_status, notice):
    """Only looks. Showing the changes is a callback of its own, so that the
    page is left alone on all the ticks without any."""
    from runtime import recall_open_book
    from store.book import outside_changes
    from store.lock import held_here
    from version import source_stamp
    outdated = "" if started_with in (None, source_stamp()) else \
        "unshelve has been updated. Restart it to use the new version."
    news = no_update
    input_dir, _ui = recall_open_book()
    # Not while this server is changing the book: the callback at work will
    # update the page, and would lose its answer if the page changed under it
    if input_dir and not (pipeline_status or {}).get("running") \
            and not held_here(input_dir):
        count = outside_changes(input_dir)
        if not shown or shown[0] != input_dir:
            # Just opened, or the page was refreshed: nothing to announce
            news = [input_dir, count, False]
        elif shown[1] != count:
            news = [input_dir, count, True]
    if news is no_update and outdated == (notice or ""):
        raise PreventUpdate
    return news, outdated


@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("store-outside-changes", "data"),
    prevent_initial_call=True,
)
def cb_show_outside_changes(changes):
    from callbacks.project_callbacks import _toast
    from store.book import BookError, open_book
    if not changes or not changes[1]:
        raise PreventUpdate
    try:
        project = open_book(changes[0])
    except (BookError, OSError) as exc:
        return no_update, _toast(str(exc), "error")
    return project, _toast("This book was changed outside the app. You see "
                           "its present state.") if changes[2] else no_update
