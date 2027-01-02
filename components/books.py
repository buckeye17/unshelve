"""The first screen: all books, what they need, and adding more."""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta

from dash import dcc, html
import dash_mantine_components as dmc

from agent import book_queue as queue
from agent import costs, preferences, shelf
from agent.book_queue import (ASKS, DONE, MIXES, WAITING, WORKING,
                              is_ready, needs_user)
from components.ui import (answer, count, dollars, heading, in_words, key,
                           keys, link, quiet, scale, sheet, soft, table, title,
                           typed)
from store import journal
from store.book import BookError

KINDS = {"pdf": "PDF", "epub": "EPUB", "text": "Text"}
_USUAL_BOOK = 250       # pages, for a price when no folder is named


def make():
    """The parts with an id are filled by callbacks.books, which draws them
    again when something has changed: what is being typed must stay."""
    return html.Div([
        dcc.Store(id="books-shown"),
        dcc.Store(id="books-again"),
        html.Div(id="books-need", className="part"),
        html.Div(id="books-work", className="part"),
        _add_books(),
        html.Div(id="books-done", className="part"),
    ], className="books")


# ── Which need the user ───────────────────────────────────────────────────────

def make_need(state: dict) -> list:
    shown = [_needs(book, "Enter" if k == 0 else str(k + 1))
             for k, book in enumerate(filter(needs_user, state["books"]))]
    if state["note"]:
        shown.insert(0, sheet(html.P(html.Mark(state["note"])),
                              "About the list", wide=True))
    return shown


def _needs(book: dict, cap: str):
    folder = book["folder"] or book["source"]
    number, main = shelf.number(folder), cap == "Enter"
    try:
        known = shelf.facts(folder)
    except BookError as exc:
        return sheet([_name(shelf.name(folder)), html.P(html.Mark(str(exc))),
                      keys(_do("remove", "Take off the list", book["id"]))],
                     "Needs you", wide=True)
    if book["state"] == ASKS:
        new = known.questions - known.follow_up
        together = f" Alike ones are together, so {known.answers} " \
                   f"answer{'s settle' if known.answers != 1 else ' settles'}" \
                   f" them." if known.answers < new else ""
        says = [html.Mark(f"{count(new, 'question')} for you."), together,
                *([" ", link(f"{known.follow_up} flagged for follow-up",
                             f"/book/{number}/follow-up"), "."]
                  if known.follow_up else [])] if new else html.Mark(
            f"{count(known.follow_up, 'question')} flagged for follow-up.")
        press = [answer(number, known.questions, known.follow_up, cap)]
    else:
        more = f", for {dollars(book['limit'])} more" \
            if book["over_limit"] and book["limit"] else ""
        says = [html.Mark("Paused."), f" {book['says']}"]
        press = [key(cap, f"Continue{more}", _id("go-on", book["id"]),
                     main=main),
                 _do("remove", "Take off the list", book["id"])]
    return sheet([
        html.Div([html.Div([
            _name(link(known.title, f"/book/{number}")), html.P(says)],
            className="grows"), keys(*press)], className="spread"),
        scale(known.pages, f"Where the questions are in the {known.pages} "
                           f"pages", asked=known.asked,
              href=f"/book/{number}/page/"),
    ], "Needs you", wide=True)


def _name(text):
    return heading(text)


def _id(what: str, book: int = 0) -> dict:
    return {"type": "list-do", "what": what, "book": book}


def _do(what: str, label: str, book: int):
    return quiet(label, _id(what, book))


# ── Which are worked on ───────────────────────────────────────────────────────

_FAR = re.compile(r"(\d+) of (\d+)")


def make_work(state: dict) -> list:
    books = state["books"]
    working = next((b for b in books if b["state"] == WORKING), None)
    line = [b for b in books if b["state"] == WAITING
            or b["state"] == ASKS and is_ready(b)]
    if working:
        shown = _working(working, state["on"])
    elif line:
        shown = [html.Div([title("Being worked on"),
                           key("S", "Start the agent", _id("start"))
                           if not state["on"] else
                           key("S", "Stop the agent", _id("stop"))],
                          className="spread"),
                 html.P(_why_waiting(state["on"], line))]
    else:
        # The list has nothing to do, but may be waiting for answers
        return [sheet([title("Being worked on"), soft(
            "Nothing just now. A book goes on by itself after your last "
            "answer." if any(map(needs_user, books)) and state["on"] else
            "Nothing just now. Add a book, and it begins.")],
            "Being worked on")]
    if line:
        shown.append(html.Div([soft("Next:"), html.Ul([html.Li([
            html.Span([shelf.name(b["source"]), html.Span(
                _tried_again(b), className="soft")]),
            _do("remove", "Take off the list", b["id"])]) for b in line])],
            className="line"))
    return [sheet(shown, "Being worked on")]


def _working(book: dict, on: bool) -> list:
    folder = book["folder"] or book["source"]
    known = shelf.facts(folder)
    far = _FAR.search(book["says"] or "")
    done = known.pages * int(far[1]) / max(1, int(far[2])) if far else None
    before = [e["did"].split("\n")[0] for e in journal.latest(folder, 2)]
    spent = f"{dollars(book['spent'])} so far"
    if book["estimate"] is not None:
        spent += f", about {dollars(book['estimate'])} in all"
    return [
        html.Div([title(link(known.title, f"/book/{shelf.number(folder)}")),
                  key("S", "Stop the agent", _id("stop")) if on else None],
                 className="spread"),
        scale(known.pages, book["says"] or "Working", here=done, done=done),
        typed([*before, (book["says"] or "Working") if on else
               "Stopping, once the page at hand is finished"]),
        soft(f"{spent}."),
    ]


def _why_waiting(on: bool, line: list[dict]) -> str:
    if not on:
        return "Stopped. Once started, the agent works on the books and " \
               "spends money on them."
    return "Starting…" if any(map(is_ready, line)) else "Waiting to try again."


def _tried_again(book: dict) -> str:
    if book["not_before"] <= time.time():
        return ""
    at = datetime.fromtimestamp(book["not_before"])
    return f" {book['says']} Tried again at {at:%H:%M}."


# ── Adding some ───────────────────────────────────────────────────────────────

def _add_books():
    chosen = preferences.books()
    return sheet([
        title("Add books"),
        dmc.Textarea(id="add-folders", autosize=True, minRows=1, maxRows=8,
                     label="Folder of a book, or of several books",
                     placeholder="C:\\Books\\My Book",
                     **{"data-enter": "#add-to-list"}),
        html.P([html.Span(id="add-says"), " ",
                quiet("Change options", "add-change", **{
                    "aria-expanded": "false", "aria-controls": "add-options"})],
               className="says"),
        html.Div(_options(chosen), id="add-options", hidden=True),
        html.Div(id="add-problem", role="alert"),
        keys(key("A", "Process with the agent", "add-to-list"),
             key("O", "Open without processing", "add-open")),
    ], "Add books")


def _options(chosen: dict) -> list:
    return [
        dmc.CheckboxGroup(
            id="add-export", value=chosen["export"], label="Files to make",
            children=dmc.Group([dmc.Checkbox(label=label, value=kind)
                                for kind, label in KINDS.items()], mt=8)),
        dmc.Checkbox(
            id="add-proofread", checked=chosen["proofread"],
            label="Proofread: compare the text of every page with its print"),
        dmc.Select(
            id="add-mix", value=chosen["mix"], label="Models",
            allowDeselect=False, data=[
                {"group": "One for each kind of work", "items": [
                    {"value": name, "label": mix[0]}
                    for name, mix in MIXES.items()]},
                {"group": "One for everything", "items": [
                    {"value": model, "label": model}
                    for model in costs.models()]}]),
        dmc.NumberInput(
            id="add-limit", value=chosen["limit"] or "", min=0,
            decimalScale=2, prefix="$", label="Most that a book may cost",
            placeholder="1.5 times its estimate"),
        dmc.Checkbox(id="add-replace", checked=False,
                     label="Replace earlier files of the same name"),
    ]


def add_says(folders: str, options: dict) -> str:
    """What happens to the books, and what it costs. Raises QueueError and
    CostError."""
    from agent.book_run import forecast
    from store.book import find_scans
    names = [f"{'an' if kind == 'epub' else 'a'} "
             f"{KINDS[kind] if kind != 'text' else 'text file'}"
             for kind in options["export"]]
    made = " and ".join(filter(None, (", ".join(names[:-1]), *names[-1:]))) \
        or "nothing yet"
    makes = f"Makes {made}{', proofread' if options['proofread'] else ''}."
    if not (folders or "").strip():
        cost = forecast(_USUAL_BOOK, queue.engines_of(options),
                        options["proofread"], "epub" in options["export"])
        return makes if cost is None else \
            f"{makes} A book of {_USUAL_BOOK} pages costs about {dollars(cost)}."
    books = queue.find_books(folders)
    cost = queue.price(books, options)
    scans = sum(len(find_scans(book)) for book in books)
    about = "There is no estimate, as this model has not been measured." \
        if cost is None else f"It costs about {dollars(cost)}."
    what = f"{in_words(len(books))} books with {scans} pages".capitalize() \
        if len(books) > 1 else f"{books[0].name}, {count(scans, 'page')}"
    return f"{what}. {makes} {about}"


# ── Finished ones ─────────────────────────────────────────────────────────────

def make_done(state: dict) -> list:
    listed = [b for b in reversed(state["books"]) if b["state"] == DONE]
    rows = [_row(b["folder"] or b["source"], b) for b in listed]
    if by_hand := [_row(folder, None) for folder in shelf.opened()]:
        rows += by_hand
    if not rows:
        return []
    return [sheet([title("Finished" if not by_hand else
                         "Finished, and opened by you"), table([
        ("Book", "38%"), ("Pages", "7%"), ("Cost", "8%"), ("Finished", "13%"),
        ("Files", "15%"), ("", "19%")], rows)], "Finished", wide=True)]


def _row(folder: str, book: dict | None):
    number = shelf.number(folder)
    what, id_ = ("remove", book["id"]) if book else ("put-away", number)
    remove = quiet("Take off the list", _id(what, id_),
                   **{"data-tip": "The book and its files stay"})
    try:
        known = shelf.facts(folder)
    except BookError as exc:
        return html.Tr([html.Th(shelf.name(folder), scope="row"),
                        html.Td(str(exc), colSpan=4), html.Td(remove)])
    files = shelf.files(folder, book)
    at = shelf.made_at(files)
    return html.Tr([
        html.Th(link(known.title, f"/book/{number}"), scope="row"),
        html.Td(known.pages),
        html.Td(dollars(book["spent"]) if book else ""),
        html.Td(when(at) if at else "Not yet"),
        html.Td(html.Div([quiet(f"Open {KINDS[kind]}", {
            "type": "open-file", "book": number, "kind": kind},
            **{"aria-label": f"Open the {KINDS[kind]} of {known.title}"})
            for kind in files], className="files")),
        html.Td(remove)])


def when(stamp: float) -> str:
    at, today = datetime.fromtimestamp(stamp), datetime.now().date()
    if at.date() == today:
        return f"Today, {at:%H:%M}"
    if at.date() == today - timedelta(days=1):
        return f"Yesterday, {at:%H:%M}"
    return f"{at:%B} {at.day}, {at.year}"
