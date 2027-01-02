"""Callbacks: which screen is shown, and what changes by itself."""
from __future__ import annotations

import re
import traceback
from urllib.parse import unquote

from dash import Input, Output, State, callback, clientside_callback, no_update
from dash.exceptions import PreventUpdate

from agent import shelf
from callbacks.acting import EXPECTED, redraw
from components import shell
from components.ui import heading, key, keys, sheet, soft

# version.source_stamp() of the code this server loaded; set by app.py
started_with: int | None = None

_ADDRESS = re.compile(
    r"/book/(\d+)(?:/(questions|follow-up(?:/([^/]+))?|page/(\d+)))?/?")


@callback(
    Output("screen", "children"),
    Output("nav", "children"),
    Output("seen", "data"),
    Input("url", "pathname"),
    Input("refresh", "data"),
    State("asked", "data"),
    State("view", "data"),
)
def cb_screen(pathname, _refresh, asked, view):
    pathname = pathname or "/"
    try:
        shown = _screen(pathname, asked, view)
    except EXPECTED as exc:
        shown = _nothing(str(exc))
    except Exception as exc:    # a defect; an empty screen would say nothing
        traceback.print_exc()
        shown = _nothing(f"This screen could not be shown: "
                         f"{type(exc).__name__}: {exc}")
    return shown, shell.nav(pathname), _state(pathname)


def _screen(pathname: str, asked, view: str):
    from components import book, books, page, questions, settings
    if pathname == "/":
        return books.make()
    if pathname == "/settings":
        return settings.make()
    if match := _ADDRESS.fullmatch(pathname):
        number = int(match[1])
        if match[4]:
            return page.make(number, int(match[4]), view)
        if match[2] == "questions":
            return questions.make(number, asked)
        if match[2]:
            return questions.make_follow_up(number, asked,
                                            unquote(match[3] or ""))
        return book.make(number)
    return _nothing("There is nothing at this address.")


def _nothing(why: str):
    return sheet([heading("Not here"), soft(why),
                  keys(key("Enter", "Back to the books", href="/",
                           main=True))], "Not here")


# ── What changes by itself ────────────────────────────────────────────────────

def _state(pathname: str):
    """What the screen depends on that others change, for those screens that
    can be drawn anew without anything being lost."""
    from components import book
    match = _ADDRESS.fullmatch(pathname)
    if not match or match[2] and not match[2].startswith("follow-up"):
        return None
    try:
        if match[2]:    # how far the new scans are
            says = book.running(shelf.folder(int(match[1])))
            # While the user may be typing an answer, only whether they are
            return bool(says) if match[3] else says
        return book.state(int(match[1]))
    except EXPECTED as exc:
        return str(exc)


@callback(
    Output("refresh", "data", allow_duplicate=True),
    Output("outdated", "children"),
    Input("tick", "n_intervals"),
    State("url", "pathname"),
    State("seen", "data"),
    State("outdated", "children"),
    prevent_initial_call=True,
)
def cb_watch(_, pathname, seen, shown):
    """An agent or the command line can change a book, and a commit unshelve
    itself, which needs a restart."""
    from version import source_stamp
    outdated = [] if started_with in (None, source_stamp()) else [soft(
        "unshelve has been updated. Restart it to use the new version.")]
    changed = _state(pathname or "/") != seen
    if not changed and bool(outdated) == bool(shown):
        raise PreventUpdate
    return redraw() if changed else no_update, outdated


# Another screen starts at its top
clientside_callback(
    "function () { window.scrollTo(0, 0);"
    " return window.dash_clientside.no_update; }",
    Output("url", "hash"),
    Input("url", "pathname"),
    prevent_initial_call=True,
)
