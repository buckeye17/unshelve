"""Callbacks: answering, and going on to the next question."""
from __future__ import annotations

import re

from dash import ALL, Input, Output, State, callback, ctx, no_update

from agent import shelf
from callbacks.acting import EXPECTED, notice, pressed, redraw
from components.questions import (BACK, EACH, LATER, NOW, name_of, progress,
                                  questions_of)
from store import questions
from store.book import read_book
from store.issues import FIXED, IssueError


@callback(
    Output("asked", "data"),
    Output("refresh", "data", allow_duplicate=True),
    Output("notice", "children", allow_duplicate=True),
    Input({"type": "answer", "choice": ALL}, "n_clicks"),
    State({"type": "own", "of": ALL}, "value"),
    State({"type": "tick", "of": ALL}, "checked"),
    State({"type": "tick", "of": ALL}, "id"),
    State("url", "pathname"),
    State("asked", "data"),
    prevent_initial_call=True,
)
def cb_answer(clicks, texts, ticks, ids, pathname, asked):
    pressed(clicks)
    number = int(re.match(r"/book/(\d+)", pathname)[1])
    asked = progress(asked, number)
    choice = ctx.triggered_id["choice"]
    try:
        if choice == BACK:
            questions.take_back(shelf.folder(number), asked["last"]["settled"])
            asked = {**asked, "last": None, "done": asked["done"][:-1]}
            return asked, redraw(), no_update
        if choice == NOW:
            return {**asked, "later": []}, redraw(), no_update
        chosen = {_name(i["of"]) for i, on in zip(ids, ticks) if on} \
            if ids else None
        asked = _carry_out(number, asked, choice, chosen,
                           (texts or [""])[0] or "")
    except EXPECTED as exc:
        return no_update, no_update, notice(f"Not saved: {exc}", wrong=True)
    return asked, redraw(), no_update


def _name(of: str):
    return int(of) if of.isdigit() else of


def _carry_out(number: int, asked: dict, choice: str, chosen: set | None,
               text: str) -> dict:
    """The answer to the question on the screen; how far the user is then."""
    folder = shelf.folder(number)
    project = read_book(folder)
    now = questions_of(project, number, asked)[0]
    names = [i.get("id", i["page"]) for i in now.issues]
    if choice == LATER:
        return {**asked, "later": [*asked["later"], now.key], "last": None}
    if choice == EACH:
        return {**asked, "apart": [*asked["apart"], *names]}
    if chosen is not None and not chosen:
        raise IssueError("Nothing is ticked.")
    added = choice == FIXED and now.kind == questions.GAP
    if added:
        _look_for_new_scans(folder, now.issues[0])
    done = questions.settle(folder, now, choice, chosen, text)
    if added:
        _process_new_scans(folder)
    places = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    name = name_of(now, places)
    return {**asked, "apart": [*asked["apart"], *(
                n for n in names if n not in done)],
            "done": [*asked["done"], [name, len(done)]],
            "last": {"settled": done, "says": f"Settled: {name}."}}


def _look_for_new_scans(folder: str, issue: dict) -> None:
    """The user has put the missing scan into the folder: add it to the book.
    Raises IssueError when there is none."""
    from store.book import open_book
    if len(open_book(folder)["pages"]) <= (issue["scans"] or 0):
        raise IssueError(f"There is no new scan in the folder. Put it beside "
                         f"the others, with a name that comes right after "
                         f"{issue['page']}.")


def _process_new_scans(folder: str) -> None:
    from runtime import submit_pipeline
    from store.book import unprocessed_pages
    if unprocessed_pages(read_book(folder)):
        submit_pipeline(folder, only_new=True)
