"""Callbacks: answering, and going on to the next question."""
from __future__ import annotations

import re
from urllib.parse import unquote

from dash import ALL, Input, Output, State, callback, ctx, no_update

from agent import close_ups, new_scans, shelf
from callbacks.acting import BLOCK_CLICKS, EXPECTED, notice, pressed, redraw
from components.questions import (BACK, CLOSE_UP, EACH, FLAG, NEW_SCAN,
                                  name_of, progress, questions_of)
from store import questions
from store.book import read_book
from store.issues import FIXED, IssueError


@callback(
    Output("asked", "data"),
    Output("refresh", "data", allow_duplicate=True),
    Output("notice", "children", allow_duplicate=True),
    Input({"type": "answer", "choice": ALL}, "n_clicks"),
    State({"type": "own", "of": ALL}, "value"),
    State({"type": "flag-note", "of": ALL}, "value"),
    State({"type": "tick", "of": ALL}, "checked"),
    State({"type": "tick", "of": ALL}, "id"),
    State("url", "pathname"),
    State("asked", "data"),
    prevent_initial_call=True,
    running=BLOCK_CLICKS,
)
def cb_answer(clicks, texts, notes, ticks, ids, pathname, asked):
    """What went wrong before is not shown any longer once something is done."""
    pressed(clicks)
    at = re.match(r"/book/(\d+)(?:/follow-up/([^/]+))?", pathname)
    number, flagged = int(at[1]), unquote(at[2] or "")
    asked = progress(asked, number)
    choice = ctx.triggered_id["choice"]
    try:
        if choice == BACK:
            folder, last = shelf.folder(number), asked["last"]
            if "flagged" in last:
                questions.flag(folder, last["flagged"], None)
                return {**asked, "last": None}, redraw(), []
            questions.take_back(folder, last["settled"])
            asked = {**asked, "last": None, "done": asked["done"][:-1]}
            return asked, redraw(), []
        chosen = {_name(i["of"]) for i, on in zip(ids, ticks) if on} \
            if ids else None
        # A question with a field for a note has no second one for the flag
        text = (texts or [""])[0] or ""
        if choice == FLAG:
            text = (notes or [text])[0] or ""
        asked = _carry_out(number, asked, choice, chosen, text, flagged)
    except EXPECTED as exc:
        return no_update, no_update, notice(f"Not saved: {exc}", wrong=True)
    return asked, redraw(), []


def _name(of: str):
    return int(of) if of.isdigit() else of


def _carry_out(number: int, asked: dict, choice: str, chosen: set | None,
               text: str, flagged: str = "") -> dict:
    """The answer to the question on the screen, which is the first one, or
    the one *flagged* for follow-up that has this key; how far the user is
    then."""
    folder = shelf.folder(number)
    project = read_book(folder)
    found = questions_of(project, number, asked)
    if choice == NEW_SCAN:
        return {**asked, "last": {"says": new_scans.take(
            folder, list(dict.fromkeys(
                i["page"] for q in found for i in q.issues
                if q.follow_up is not None)))}}
    if choice == CLOSE_UP:
        return {**asked, "last": {"says": close_ups.read(folder)}}
    now = next((q for q in found
                if (q.key if q.follow_up is not None else "") == flagged), None)
    if now is None:
        raise IssueError("This question is not open any more.")
    names = [i.get("id", i["page"]) for i in now.issues]
    if choice == EACH:
        return {**asked, "apart": [*asked["apart"], *names]}
    if chosen is not None and not chosen:
        raise IssueError("Nothing is ticked.")
    places = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    name = name_of(now, places)
    if choice == FLAG:
        names = [n for n in names if chosen is None or n in chosen]
        questions.flag(folder, names, text)
        return {**asked, "last": {
            "flagged": names, "says": f"Flagged for follow-up: {name}."}}
    added = choice == FIXED and now.kind == questions.GAP
    if added:
        _look_for_new_scans(folder, now.issues[0])
    done = questions.settle(folder, now, choice, chosen, text)
    if added:
        _process_new_scans(folder)
    return {**asked, "apart": [*asked["apart"], *(
                n for n in names if n not in done)],
            "done": [*asked["done"], [name, len(done)]],
            "last": {"settled": done, "says": f"Settled: {name}."}}


def _look_for_new_scans(folder: str, issue: dict) -> None:
    """The user has put the missing scan into the folder: add it to the book.
    Raises IssueError when there is none."""
    from store.book import open_book
    new_scans.fetch(folder)
    if len(open_book(folder)["pages"]) <= (issue["scans"] or 0):
        raise IssueError(f"There is no new scan. Save it in the folder for "
                         f"rescans, with a name that comes right after "
                         f"{issue['page']}.")


def _process_new_scans(folder: str) -> None:
    from runtime import submit_pipeline
    from store.book import unprocessed_pages
    if unprocessed_pages(read_book(folder)):
        submit_pipeline(folder, only_new=True)
