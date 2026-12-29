"""The window of the queue: books that unshelve's own agent takes through their
work, and the form that adds some."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from dash import html
import dash_mantine_components as dmc

from agent.book_queue import (ASKS, DONE, MIXES, PAUSED, WAITING, WORKING,
                              is_ready, needs_user, questions)

_FORMAT_NAMES = {"pdf": "PDF", "epub": "EPUB", "text": "Text"}


def build_queue_modal() -> dmc.Modal:
    """Filled by callbacks.queue_callbacks."""
    from agent import costs
    surface = {"backgroundColor": "var(--surface)", "color": "var(--text)"}
    return dmc.Modal(
        id="queue-modal", title="Queue", opened=False, size="xl",
        styles={"content": surface, "header": surface},
        children=[
            html.Div(id="queue-head", className="queue-head"),
            html.Div(id="queue-list"),
            html.Div("Add books", className="queue-title"),
            dmc.Textarea(
                id="queue-folders", size="xs", autosize=True, minRows=2,
                maxRows=8, debounce=600, label="Folders",
                description="One per line. A folder that holds several books "
                            "adds them all.",
                placeholder="C:\\Books\\My Book"),
            html.Div([
                dmc.CheckboxGroup(
                    id="queue-export", value=["pdf"], size="xs",
                    label="Files to make", children=dmc.Group([
                        dmc.Checkbox(label=name, value=value, size="xs")
                        for value, name in _FORMAT_NAMES.items()], mt=6)),
                dmc.NumberInput(
                    id="queue-limit", size="xs", min=0, decimalScale=2,
                    prefix="$", debounce=600, w=210,
                    label="Most that a book may cost",
                    placeholder="1.5 x its estimate"),
            ], className="queue-row"),
            dmc.Select(
                id="queue-mix", size="xs", value="default", label="Model",
                allowDeselect=False, data=[
                    {"group": "A model for each kind of work", "items": [
                        {"value": key, "label": mix[0]}
                        for key, mix in MIXES.items()]},
                    {"group": "One model for everything", "items": [
                        {"value": model, "label": model}
                        for model in costs.models()]}]),
            dmc.Checkbox(
                id="queue-proofread", size="xs", mt=12, checked=True,
                label="Proofread the text: compare every page with its print"),
            dmc.Checkbox(
                id="queue-replace", size="xs", mt=8, checked=False,
                label="Replace earlier files of the same name"),
            html.Div(id="queue-price", className="queue-note"),
            html.Div(id="queue-error", className="open-dialog-error"),
            html.Div(html.Button("Add to the queue", id="btn-queue-add",
                                 className="btn btn-accent", n_clicks=0),
                     style={"textAlign": "right"}),
            html.Div("Spending", className="queue-title"),
            html.Div([
                dmc.NumberInput(
                    id="queue-month-limit", size="xs", min=0, decimalScale=2,
                    prefix="$", debounce=600, w=210, placeholder="No limit",
                    label="Most per month, for all books"),
                html.Div(id="queue-month", className="queue-note"),
            ], className="queue-row"),
        ])


# ── What the callbacks fill in ────────────────────────────────────────────────

def button_label(state: dict) -> str:
    """For the button at the top, which is all there is to see while the
    window is closed."""
    if any(b["state"] == WORKING for b in state["books"]):
        label = "Queue ▸"
    else:
        label = "Queue"
    needed = sum(map(needs_user, state["books"]))
    return f"{label} ({needed})" if needed or state["note"] else label


def make_head(state: dict) -> list:
    books = state["books"]
    working = next((b for b in books if b["state"] == WORKING), None)
    if state["note"]:
        says = state["note"]
    elif not books:
        says = "No books yet."
    elif working and not state["on"]:
        says = "Stopping, once the page being worked on is finished."
    elif working:
        says = f"Working on {_name(working)}."
    elif state["on"]:
        says = "Starting…" if any(map(is_ready, books)) else \
            "Waiting to try again." \
            if any(b["state"] == WAITING for b in books) else \
            "Waiting for your answers. A book goes on by itself after the last."
    elif any(b["state"] in (WAITING, ASKS) for b in books):
        says = "Stopped. Start works on the books and spends money on them."
    else:
        says = "Nothing is left to do."
    shown = [html.Div(says, style={"flex": "1"})]
    if state["on"]:
        shown.append(_do("stop", "Stop", "What is finished is kept"))
    elif any(b["state"] in (WAITING, ASKS) for b in books):
        shown.append(_do("start", "Start", "Work on the books, one by one",
                         accent=True))
    return shown


def make_list(state: dict) -> list:
    return [_book(book) for book in state["books"]]


def _name(book: dict) -> str:
    return Path(book["source"]).name


def _book(book: dict) -> html.Div:
    number, state = book["id"], book["state"]
    buttons = []
    if state in (ASKS, PAUSED, DONE) and book["folder"]:
        asks = state == ASKS and needs_user(book)
        buttons.append(html.Button(
            "Answer" if asks else "Open", n_clicks=0,
            id={"type": "queue-open", "book": number},
            title="Open this book in the app",
            className="btn btn-sm" + (" btn-accent" if asks else "")))
    if state == PAUSED:
        more = f" (${book['limit']:.2f} more)" \
            if book["over_limit"] and book["limit"] else ""
        buttons.append(_do("go-on", f"Go on{more}", "Work on it again. What is "
                           "finished is kept", number))
    if state == WAITING and book["not_before"] > time.time():
        buttons.append(_do("go-on", "Try now", "Don't wait any longer", number))
    buttons.append(_do("remove", "Remove", "Take it off this list. The book "
                       "and its files stay", number))
    place = book["source"]
    if book["folder"] and book["folder"] != place:
        place += f"\nWorked on in {book['folder']}"
    return html.Div([
        html.Div([
            html.Div(_name(book), className="queue-name", title=place),
            html.Div(_says(book), className="queue-says"),
            html.Div(_about(book), className="queue-note"),
        ], style={"flex": "1", "minWidth": "0"}),
        html.Div(buttons, className="queue-buttons"),
    ], className=f"queue-book {state}")


def _says(book: dict) -> str:
    state, says = book["state"], book["says"]
    if state == WORKING:
        return says or "Working"
    if state == ASKS:
        asked = questions(book["folder"])
        if asked:
            return f"{asked} question{'s' * (asked != 1)} for you"
        return "All answered: next in line" if is_ready(book) else \
            f"{book['folder']} can't be reached"
    if state == PAUSED:
        return f"Paused. {says}"
    if state == DONE:
        return f"Finished: {says}"
    if book["not_before"] > time.time():
        at = datetime.fromtimestamp(book["not_before"]).strftime("%H:%M")
        return f"{says} Tried again at {at}."
    return "Waiting its turn"


def _about(book: dict) -> str:
    parts = [", ".join(_FORMAT_NAMES[f] for f in book["export"])]
    if book["proofread"]:
        parts.append("proofread")
    cost = f"${book['spent']:.2f} spent"
    if book["estimate"] is not None:
        cost += f", estimated ${book['estimate']:.2f}"
    if book["allowed"] is not None:
        cost += f", at most ${book['allowed']:.2f}"
    parts.append(cost)
    return " · ".join(parts)


def _do(what: str, label: str, title: str, book: int = 0,
        accent: bool = False) -> html.Button:
    return html.Button(label, title=title, n_clicks=0,
                       id={"type": "queue-do", "what": what, "book": book},
                       className="btn btn-sm" + (" btn-accent" * accent))
