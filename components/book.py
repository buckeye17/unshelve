"""The screen of one book: its files, what was changed in it, and how it was
processed."""
from __future__ import annotations

from pathlib import Path

from dash import dcc, html
import dash_mantine_components as dmc

import runtime
from agent import book_queue as queue
from agent import preferences, shelf
from components.books import KINDS
from components.ui import (answer, count, dollars, excerpt, heading, key,
                           keys, link, marked, quiet, scale, see_follow_ups, sheet,
                           soft, table, title, typed)
from config import PROJECT_FILE_NAME
from pipeline import recipe
from pipeline.book.corrections import word_changes
from store import changes
from store.book import kept_pages, open_book, unprocessed_pages
from store.changes import PAGES, STRUCTURE, TEXT, YOURS
from store.issues import WITH_AGENT

_SORTS = {None: "All", TEXT: "Text", STRUCTURE: "Headings and notes",
          PAGES: "Pages", YOURS: "Your answers"}
MOST = 60           # changes shown at once
# How long after its files a change to the book is no part of making them
_SLACK = 5

STEPS = {"orientation": "Turn upright", "deskew": "Straighten",
         "dewarp": "Flatten", "crop": "Crop", "enhance": "Lighting",
         "margin": "Margins", "scale": "Size", "binarize": "Black and white",
         "ocr": "Read the text"}


def make(number: int):
    project = open_book(shelf.folder(number))
    folder = project["input_dir"]
    book = shelf.on_the_list(folder)
    found = changes.found(folder, project)
    return html.Div([
        dcc.Store(id="changes-shown", data={"sort": None, "most": MOST}),
        _head(number, project, book, found),
        html.Div([_changes(project, book, found),
                  _recipe(number, project, book)], className="two"),
    ], className="screen")


def is_processed(number: int) -> bool:
    """Whether this app processes the book just now."""
    run = _run(shelf.folder(number))
    return bool(run and run["running"])


def state(number: int) -> list:
    """What the screen shows that changes by itself."""
    folder = shelf.folder(number)
    book = shelf.on_the_list(folder) or {}
    try:
        stat = (Path(folder) / PROJECT_FILE_NAME).stat()
        # As text: a browser rounds numbers as large as this one
        stamp = f"{stat.st_mtime_ns} {stat.st_size}"
    except OSError:
        stamp = None
    # A book that is worked on changes all the time; how far it is, is enough
    at_work = book.get("state") == queue.WORKING
    return [None if at_work else stamp, book.get("state"), book.get("says"),
            _running(folder), [str(p) for p in shelf.files(folder).values()]]


# ── The head ──────────────────────────────────────────────────────────────────

def _head(number: int, project: dict, book: dict | None, found: list):
    details = project["export_settings"]["epub"]
    pages = kept_pages(project)
    about = ", ".join(filter(None, (
        count(len(pages), "page"),
        project.get("outline") and count(len(project["outline"]), "chapter"),
        details.get("isbn") and f"ISBN {details['isbn']}")))
    author = details.get("author")
    places = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    known = shelf.facts(project["input_dir"])
    return sheet([
        html.Div([html.Div([
            heading(shelf.title_of(project)),
            html.P([f"{author.rstrip('.')}. " if author else "", about, ". ",
                    quiet("Edit title and author", "details-open")],
                   className="soft says")], className="grows"),
            _what_to_do(number, project, book, known)], className="spread"),
        html.Div(_details(details), id="details", hidden=True),
        scale(len(places), f"Where something was changed in the "
              f"{len(places)} pages", asked=known.asked,
              changed=[places[c.page] for c in found if c.page],
              href=f"/book/{number}/page/"),
        *_going_on(project, book),
    ], "The book", wide=True)


def _details(details: dict) -> list:
    return [html.Div([dmc.TextInput(
        id={"type": "detail", "name": name}, label=label,
        value=details.get(name) or "", **{"data-enter": "#details-keep"})
        for name, label in (("title", "Title"), ("author", "Author"),
                            ("language", "Language, such as en"),
                            ("isbn", "ISBN"))], className="fields"),
        keys(key("Enter", "Save", "details-keep", **{"data-key": ""}))]


def _do(cap: str, label: str, what: str, main: bool = False):
    return key(cap, label, {"type": "book-do", "what": what}, main=main)


def _what_to_do(number: int, project: dict, book: dict | None, known):
    folder = project["input_dir"]
    files = shelf.files(folder, book)
    show = key("F", "Open the folder", {
        "type": "open-file", "book": number, "kind": "folder"})
    if _running(folder):
        return keys(_do("S", "Stop processing", "stop")
                    if runtime.running_book() else None, show)
    at = book and book["state"]
    if at == queue.WORKING or at == queue.WAITING:
        return keys(show)
    ask = answer(number, known.questions, known.follow_up) \
        if known.questions else None
    flagged = see_follow_ups(number, "U") \
        if 0 < known.follow_up < known.questions else None
    if at in (queue.ASKS, queue.PAUSED):
        return keys(ask, flagged, show)
    if unprocessed_pages(project):
        return keys(_do("Enter", "Process without the agent", "process",
                        main=True),
                    _do("A", "Process with the agent", "again"), show)
    old = files and _changed_since(project, files)
    make_ = None if known.questions else _do(
        "M" if files and not old else "Enter",
        "Make the files again" if files else "Make the files", "files",
        main=not files or bool(old))
    caps = {"pdf": "P", "epub": "E", "text": "T"}
    open_ = [key("Enter" if k == 0 and not old and not ask else caps[kind],
                 f"Open the {KINDS[kind]}" if kind != "text" else
                 "Open the text",
                 {"type": "open-file", "book": number, "kind": kind},
                 main=k == 0 and not old and not ask)
             for k, kind in enumerate(files)]
    # The files of now come first, unless they are out of date
    return keys(ask, flagged, make_ if old or not files else None, *open_, show,
                make_ if files and not old else None)


def _changed_since(project: dict, files: dict) -> bool:
    try:
        changed = (Path(project["input_dir"]) / PROJECT_FILE_NAME).stat()
    except OSError:
        return False
    return changed.st_mtime > shelf.made_at(files) + _SLACK


# ── What is going on ──────────────────────────────────────────────────────────

_PHASES = {"pages": ("Processing", "done", "total"),
           "margins": ("Evening the margins", "margin_done", "margin_total"),
           "blanks": ("Looking for blank pages", "blank_done", "blank_total"),
           "verifying": ("Checking the page numbers", "verify_done",
                         "verify_total"),
           "text": ("Reading the text", "text_done", "text_total")}


def _run(folder) -> dict | None:
    """How far this app's last processing is, or how it ended, if it was of
    this book."""
    # Asked first: following a run takes a process of its own
    if not runtime.same_folder(runtime.run_layout()["input_dir"], folder):
        return None
    return runtime.poll_pipeline(seen=1 << 60)[0]


def _running(folder) -> str | None:
    """What this app itself does with the book just now: not the agent."""
    export = runtime.poll_export()
    if not export.get("done", True) \
            and runtime.same_folder(export.get("folder"), folder):
        return export.get("progress") or "Making the files"
    run = _run(folder)
    if not run or not run["running"]:
        return None
    says, done, total = _PHASES[run["phase"]]
    return "Stopping, once the pages at hand are finished" \
        if run["cancelling"] else f"{says}: {run[done]} of {run[total]} pages"


def _going_on(project: dict, book: dict | None) -> list:
    folder = project["input_dir"]
    if says := _running(folder):
        return [typed([says])]
    lines = []
    if book and book["state"] == queue.WORKING:
        return [typed([book["says"] or "The agent is at work"])]
    if book and book["state"] == queue.WAITING:
        lines.append("It is on the list and waits for its turn.")
    if book and book["state"] == queue.PAUSED:
        lines.append(f"Paused. {book['says']}")
    files = shelf.files(folder, book)
    if files and _changed_since(project, files):
        lines.append("The book was changed after its files were made.")
    left = sum(i["state"] == WITH_AGENT for i in project["issues"])
    if left and (not book or book["state"] == queue.DONE):
        lines.append(f"{count(left, 'note')} for the agent: put the book on "
                     f"the list for it to see to.")
    ended = runtime.poll_export()
    if ended.get("done") and runtime.same_folder(
            ended.get("folder"), folder):
        lines += filter(None, (ended["error"] and
                               f"The files were not made: {ended['error']}",
                               ended["warning"]))
    if run := _run(folder):
        lines += filter(None, (*run["errors"][:5], run["text_error"]))
    return [html.P(line) for line in lines]


# ── What was changed ──────────────────────────────────────────────────────────

def _changes(project: dict, book: dict | None, found: list):
    if not found:
        return sheet([title("What was changed"), soft("Nothing yet.")],
                     "What was changed")
    sorts = [None, *(s for s in _SORTS if s and any(c.sort == s
                                                    for c in found))]
    return sheet([
        title("What the agent did" if book else "What was changed"),
        html.P(_sum_up(found, book)),
        html.Div([quiet(_SORTS[sort], {"type": "changes-of", "sort":
                                       sort or ""}, pressed=sort is None)
                  for sort in sorts], className="choices", role="group",
                 **{"aria-label": "Show"}) if len(sorts) > 2 else None,
        html.Div(list_changes(project, found, None, MOST), id="changes"),
    ], "What was changed", className="settled")


def _sum_up(found: list, book: dict | None) -> str:
    """As in "It corrected 622 places in the text and set what 112 passages
    are. You settled 34 questions. It cost $1.17."""
    text = sum(c.sort == TEXT for c in found)
    passages = sum(c.key.startswith("role|") for c in found)
    pictures = sum(c.key.startswith("pictures|") for c in found)
    crops = sum(c.sort == PAGES and c.key.endswith("|crop") for c in found)
    blank = sum(c.sort == PAGES and c.key.startswith("is_blank|")
                for c in found)
    other = sum(c.sort == PAGES for c in found) - crops - blank
    did = [f"corrected {count(text, 'line')} of the text" if text else "",
           f"set what {count(passages, 'passage')} "
           f"{'is' if passages == 1 else 'are'}" if passages else "",
           f"marked the pictures on {count(pictures, 'page')}"
           if pictures else "",
           f"changed {count(crops, 'crop')}" if crops else "",
           f"marked {count(blank, 'blank page')}" if blank else "",
           f"changed {count(other, 'other page')}" if other else ""]
    did = [part for part in did if part]
    says = ""
    if did:
        says = "It " + (", ".join(did[:-1]) + " and " + did[-1]
                        if len(did) > 1 else did[0]) + ". "
    yours = sum(c.sort == YOURS for c in found)
    if yours:
        says += f"You decided {count(yours, 'thing')}. "
    if book and book["spent"]:
        says += f"It cost {dollars(book['spent'])}."
    return says.strip()


def list_changes(project: dict, found: list, sort: str | None,
                 most: int) -> list:
    number = shelf.number(project["input_dir"])
    places = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    wanted = [c for c in found if sort in (None, c.sort)]
    rows = [_change(c, number, places.get(c.page)) for c in wanted[:most]]
    shown = [table([("Page", "11%"), ("Change and reason", "71%"),
                    ("", "18%")], rows)]
    if len(wanted) > most:
        shown.append(keys(key(
            "N", f"Show more, {len(wanted) - most} are left",
            {"type": "changes-of", "sort": "more"})))
    return shown


def what_changed(change) -> list:
    if change.before is None:
        return [change.says]
    before, after = word_changes(change.before, change.after)
    if change.before == change.after:
        return [f"{change.says}: “", *marked(excerpt(before)), "”"]
    if not change.after:
        return ["“", *marked(excerpt(before)), "” removed"]
    return ["“", *marked(excerpt(before)), "” to “",
            *marked(excerpt(after)), "”"]


def _change(change, number: int, place: int | None):
    return html.Tr([
        html.Th(link(place, f"/book/{number}/page/{place}") if place else
                "All", scope="row"),
        html.Td([html.Div(what_changed(change)),
                 html.Div(change.why, className="soft small")
                 if change.why else None]),
        html.Td(quiet("Undo", {"type": "take-back", "key": change.key},
                      **{"aria-label": "Undo: " + (
                          f"page {place}" if place else "the whole book")}))])


# ── How it was processed ──────────────────────────────────────────────────────

def _recipe(number: int, project: dict, book: dict | None):
    """The steps with their tools and settings. Where somebody has chosen
    them for this book: why."""
    rows = [_step(project, step) for step in recipe.describe(project)
            if step["on"] or step["choice"] or not step["standard"]]
    return sheet([
        title("How this book was processed"),
        *_setup(project),
        table([("Step", "38%"), ("Tool", "62%")], rows, "narrow"),
        *_faults(number, project),
        html.Div(_again(project, book), id="again"),
    ], "How this book was processed")


def _setup(project: dict) -> list:
    """What was found on the sample pages, before the whole book was
    processed."""
    setup = project.get("setup")
    if not setup:
        return []
    tried = f"The steps were tried on {count(len(setup['pages']), 'page')} " \
            f"first." if setup["pages"] else ""
    return [html.P(setup["why"]), soft(tried)]


def _step(project: dict, step: dict):
    choice = step["choice"] or {}
    config = next(c for c in project["stage_configs"]
                  if c["stage"] == step["stage"])
    small = [f"{value['label']}: {_in_words(value['value'])}"
             for value in step["settings"] + step["by_hand"]]
    small += [choice.get("by_user") and "Chosen by you", choice.get("why"),
              step["on"] and _differently(project, config)]
    return html.Tr([
        html.Th(STEPS[step["stage"]], scope="row"),
        html.Td([html.Div(step["tool"] if step["on"] else "Left out"),
                 *(html.Div(line, className="soft small")
                   for line in small if line)])])


def _in_words(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    return str(value)


def _faults(number: int, project: dict) -> list:
    """What the agent found that no tool and no setting cures."""
    if not project.get("faults"):
        return []
    places = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    shown = []
    for fault in project["faults"]:
        pages = [places[name] for name in fault["pages"] if name in places]
        links = [part for place in pages for part in (
            ", ", link(place, f"/book/{number}/page/{place}"))][1:]
        shown.append(html.Li([
            html.Div(f"{STEPS[fault['step']]}: {fault['saw']}"),
            html.Div(["Page " if len(pages) == 1 else "Pages ", *links],
                     className="soft small") if pages else None]))
    return [html.P("The agent found faults of unshelve itself, which no "
                   "tool or setting cures:"),
            html.Ul(shown, className="faults")]


def _differently(project: dict, config: dict) -> str | None:
    """On how many pages the step was done in another way."""
    entries = [(p.get("transforms") or {}).get(config["stage"]) or {}
               for p in kept_pages(project)]
    other = sum(bool(e.get("tool_override") or e.get("manual_override")
                     and not e.get("from_settings")) for e in entries)
    return f"Otherwise on {count(other, 'page')}" if other else None


def _again(project: dict, book: dict | None) -> list:
    from version import makes_pages_anew
    if book and book["state"] != queue.DONE or _running(project["input_dir"]) \
            or unprocessed_pages(project):
        return []
    record = project.get("processed")
    better = record and makes_pages_anew(record.get("commit"))
    return [html.P("unshelve has improved since then.") if better else None,
            keys(_do("R", "Process it again…", "ask-again"),
                 None if book else
                 _do("A", "Process with the agent", "again"))]


def sure(project: dict, book: dict | None) -> list:
    """Before a book that was finished is worked on anew. Enter is for the
    suggestion at the top of the screen."""
    if not book:
        return [html.P("Every page is processed anew on this computer. What "
                       "you set by hand stays. It takes a few minutes and "
                       "costs nothing."),
                keys(_do("Y", "Yes, process it again", "process-all"),
                     _do("L", "Cancel", "leave"))]
    cost = queue.price([Path(book["source"])], {**preferences.books(), **{
        name: book[name] for name in ("export", "proofread", "mix")}})
    says = "" if cost is None else \
        f" It costs about {dollars(cost)} if every page comes out " \
        f"differently, and less where one comes out as before."
    return [html.P(f"The pages are processed anew, the agent checks what "
                   f"changed, and the files are replaced.{says}"),
            keys(_do("Y", "Yes, process it again", "again"),
                 _do("L", "Cancel", "leave"))]
