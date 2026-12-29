"""The screen where the user is asked, one question at a time."""
from __future__ import annotations

from dash import html
import dash_mantine_components as dmc

import page_images
from agent import shelf
from components.ui import (count, heading, in_words, key, keys, link, marked,
                           quiet, scale, sheet, soft, table)
from pipeline.book.corrections import word_changes
from store.book import find_page, read_book
from store.issues import (AGENT, AS_READ, DROP, FINE, FIXED, LEAVE_OUT, OWN, RECOMMENDED, WITH_AGENT, line_of, text_of)
from store.questions import (BLANK, GAP, GONE, LINE, LOOK, PAGE, SAME, STRAY,
                             TWICE, UNFINISHED, Question, open_questions)

# Keys that settle nothing: put it off, one by one, those put off, take back
LATER, EACH, NOW, BACK = "later", "each", "now", "back"

START = {"book": None, "later": [], "apart": [], "done": [], "last": None}


def progress(asked: dict | None, number: int) -> dict:
    """How far the user is with the questions of this book: those put off for
    *later*, the issues to be looked at one by one (*apart*), what is *done*,
    and what the *last* answer settled."""
    return asked if asked and asked["book"] == number \
        else {**START, "book": number}


def questions_of(project: dict, number: int, asked: dict) -> list[Question]:
    """All that are open, those put off at the end."""
    listed = shelf.on_the_list(project["input_dir"])
    # An agent goes through the pages in Review itself
    found = open_questions(project, asked["apart"], review=listed is None)
    return sorted(found, key=lambda q: q.key in asked["later"])


def make(number: int, asked: dict | None):
    folder = shelf.folder(number)
    project, asked = read_book(folder), progress(asked, number)
    found = questions_of(project, number, asked)
    if not found or found[0].key in asked["later"]:
        return _none_left(project, number, asked, len(found))
    now, *rest = found
    places = _places(project)
    here = sorted({places[i["page"]] for i in now.issues})
    others = [places[i["page"]] for q in rest for i in q.issues]
    at = "Page" if len(here) == 1 else "Pages"
    return html.Div([
        scale(len(places), f"{at} {here[0]}"
              + (f" to {here[-1]}" if len(here) > 1 else "")
              + f" of {len(places)}, and where the other questions are",
              here=here[0], asked=others, href=f"/book/{number}/page/"),
        html.Div([
            _list(project, number, asked, now, rest, places),
            sheet([*_question(project, number, now, places),
                   _last(asked)], "Question", className="question"),
        ], className="beside"),
    ], className="screen")


def _places(project: dict) -> dict[str, int]:
    return {p["filename"]: i for i, p in enumerate(project["pages"], 1)}


# ── The list beside it ────────────────────────────────────────────────────────

def _list(project, number, asked, now, rest, places):
    def row(name: str, how_many: int, look: str = "", **more):
        return html.Li([html.Span(how_many, className="how-many"),
                        html.Span(name)], className=look, **more)
    return html.Aside([
        html.P(link(shelf.title_of(project), f"/book/{number}")),
        html.Ol([
            *(row(name, how_many, "settled") for name, how_many
              in asked["done"]),
            row(name_of(now, places), len(now.issues), "now",
                **{"aria-current": "step"}),
            *(row(name_of(q, places) + (
                ", later" if q.key in asked["later"] else ""), len(q.issues))
              for q in rest)])])


def name_of(question: Question, places: dict[str, int]) -> str:
    page = places.get(question.issues[0]["page"], 0)
    return {
        GAP: "A page may be missing", TWICE: f"Page {page} scanned twice",
        PAGE: f"Page {page}", LINE: f"A line on page {page}",
        SAME: "The same word in several lines", STRAY: "Stray bits of text",
        GONE: "Corrections without a line",
        UNFINISHED: "Pages the agent left unfinished",
        BLANK: "Pages that may be blank", LOOK: "Pages in doubt",
    }[question.kind]


# ── The question ──────────────────────────────────────────────────────────────

def _question(project, number, question, places) -> list:
    if question.together and len(question.issues) > 1:
        return _together(project, number, question, places)
    issue = question.issues[0]
    page = find_page(project, issue["page"])
    make = {GAP: _gap, TWICE: _twice}.get(question.kind, _page)
    if question.kind in (LINE, SAME, STRAY, GONE):
        make = _line
    return make(project, number, question, issue, page, places[issue["page"]])


def _answer(choice: str, cap: str, label: str, main: bool = False):
    return key(cap, label, {"type": "answer", "choice": choice}, main=main)


def _own(label: str, value: str, enter: bool = True):
    """A field of the user's own: what the line says, where Enter presses the
    key of _use_mine, or a note."""
    return dmc.Textarea(
        id={"type": "own", "of": "question"}, value=value, label=label,
        autosize=True, minRows=1, maxRows=6,
        **{"data-enter": ".own-answer"} if enter else {})


def _use_mine():
    """Shown in place of the suggested answer while the user is typing."""
    return key("Enter", "Use mine", {"type": "answer", "choice": OWN},
               main=True, className="own-answer", **{"data-key": ""})


def _row(name: str, text):
    return html.Div([html.Span(name, className="soft"), html.Span(text)],
                    className="reading")


def _says(*texts) -> list:
    return [html.P(text) for text in texts if text]


def _line(project, number, question, issue, page, place) -> list:
    text = None
    try:
        text = text_of(project, issue["page"])
    except (OSError, KeyError, ValueError):
        pass
    at = line_of(issue, text)
    if text is not None and at is None:
        before, after = word_changes(issue["read"], issue["text"] or "")
        return [
            heading(f"A corrected line is not on page {place} any more. "
                    f"Drop the correction?"),
            *_says("The page was read again, and its lines came out "
                   "differently."),
            html.Div([_row("Was read as", marked(before)),
                      _row("Corrected to", marked(after) or "(no text)")]),
            keys(_answer(DROP, "Enter", "Drop it", main=True), _later()),
            _whole(number, place)]
    reads = text.lines[at] if text is not None else issue["read"]
    guess = issue["text"]
    print_ = [] if text is None else [html.Img(
        src=page_images.line_address(number, issue, project, page),
        className="print", alt=f"The printed line. It was read as: {reads}")]
    if guess is None:
        return [
            heading(f"What does this line on page {place} say?"), *print_,
            html.Div([_row("Read as", reads), _own("Yours", reads)],
                     className="readings"),
            *_says(issue["saw"], issue["recommends"]),
            keys(key("Enter", "Type what it says", None, main=True,
                     className="own-focus"),
                 _use_mine(),
                 _answer(AS_READ, "K", "Keep as read"), _later()),
            _whole(number, place)]
    before, after = word_changes(reads, guess)
    if guess:
        asks, use = f"Is this what the line on page {place} says?", \
            "Use the suggestion"
    else:
        asks, use = f"Is this on page {place} a stray bit of text? " \
                    f"It would be removed.", "Remove it"
    return [
        heading(asks), *print_,
        html.Div([_row("Read as", marked(before)),
                  _row("Suggestion", marked(after) or "(no text)"),
                  _own("Yours", guess or reads)], className="readings"),
        *_says(issue["saw"], issue["recommends"]),
        keys(_answer(RECOMMENDED, "Enter", use, main=True),
             key("T", "Type my own", className="own-focus"),
             _use_mine(),
             _answer(AS_READ, "K", "Keep as read"), _later()),
        _whole(number, place)]


def _gap(project, number, question, issue, page, place) -> list:
    around = [i for i in (place, place + 1) if i <= len(project["pages"])]
    return _beside([
        heading("A page may be missing here. Do you have it?"),
        *_says(issue["saw"], issue["recommends"]),
        soft("To add it, put its scan into the folder of the book, with a "
             "name that comes right after ", html.Code(issue["page"]), "."),
        keys(_answer(FINE, "Enter", "Go on without it", main=True),
             _answer(FIXED, "A", "I have added it"),
             key("F", "Show the folder", {"type": "open-file", "book": number,
                                          "kind": "folder"}), _later()),
    ], _pictures(project, number, around))


def _twice(project, number, question, issue, page, place) -> list:
    other = (page.get("page_number") or {}).get("duplicate_of")
    copy = next((i for i, p in enumerate(project["pages"], 1)
                 if p["index"] == other), None)
    shown = sorted({place, copy or max(1, place - 1)})
    return _beside([
        heading(f"Page {place} seems to be the same as another one. Leave "
                f"this copy out?"),
        *_says(issue["saw"], issue["recommends"]),
        keys(_answer(LEAVE_OUT, "Enter", f"Leave out page {place}", main=True),
             _answer(FINE, "K", "Keep both"), _later()),
    ], _pictures(project, number, shown))


def _page(project, number, question, issue, page, place) -> list:
    if "reasons" in issue:
        blank = question.kind == BLANK
        return _beside([
            heading(f"Is page {place} blank?" if blank else
                    f"Is page {place} fine as it is?"),
            *_says(_doubts(issue)),
            keys(_answer(BLANK, "Enter", "It is blank", main=True) if blank
                 else None,
                 _answer(FINE, "K" if blank else "Enter", "Fine as it is",
                         main=not blank),
                 _repair(number, place), _later()),
        ], _pictures(project, number, [place]))
    unfinished = question.kind == UNFINISHED
    return _beside([
        heading(f"The agent did not finish page {place}. Shall it try again?"
                if unfinished else f"Is page {place} fine as it is?"),
        *_says(issue["saw"], None if unfinished else issue["recommends"]),
        _own("A note, if you want to leave one", issue["note"], enter=False),
        keys(_answer(AGENT, "Enter", "Let it try again", main=True),
             _answer(FINE, "K", "Fine as it is"),
             _repair(number, place), _later()) if unfinished else
        keys(_answer(FINE, "Enter", "Fine as it is", main=True),
             _answer(AGENT, "G", "Let the agent see to it"),
             _answer(FIXED, "D", "I have repaired it"),
             _repair(number, place), _later()),
    ], _pictures(project, number, [place]))


def _doubts(issue: dict) -> str:
    return f"unshelve is not sure about it: {', '.join(issue['reasons'])}."


def _repair(number: int, place: int):
    return key("P", "Look at the page", href=f"/book/{number}/page/{place}")


def _later():
    return key("L", "Later", {"type": "answer", "choice": LATER})


def _whole(number: int, place: int):
    return html.P(link("See the whole page", f"/book/{number}/page/{place}",
                       **{"data-key": "P"}))


def _beside(words: list, pictures) -> list:
    """The keys stay in sight, however tall the pictures are."""
    return [html.Div([html.Div(words, className="words"), pictures],
                     className="with-pictures")]


def _pictures(project, number, places: list[int]):
    return html.Div([html.Figure([
        dmc.Anchor(html.Img(
            src=page_images.address(number, project, project["pages"][i - 1],
                                    i, page_images.FINISHED),
            alt=f"Page {i}"), href=f"/book/{number}/page/{i}", refresh=False),
        html.Figcaption(f"Page {i}")]) for i in places],
        className="pictures")


# ── Several at once ───────────────────────────────────────────────────────────

def _together(project, number, question, places) -> list:
    found, kind = question.issues, question.kind
    many = in_words(len(found))
    all_ = "both" if len(found) == 2 else f"all {many}"
    those = many.capitalize()
    asks, why, enter, second = {
        GONE: (f"{those} corrected lines are not on their pages any more. "
               f"Drop the corrections?",
               "The pages were read again and their lines came out "
               "differently, so these corrections have no place.",
               (DROP, f"Drop {all_}"), None),
        STRAY: (f"{those} stray bits of text would be removed. Is that right?",
                "They are parts of other lines, or no print at all.",
                (RECOMMENDED, f"Remove {all_}"), (AS_READ, "K", "Keep them")),
        SAME: (f"{those} lines have the same misreading. Correct {all_}?", "",
               (RECOMMENDED, f"Correct {all_}"), (AS_READ, "K", "Keep as read")),
        UNFINISHED: (f"The agent did not finish {many} pages. Shall it try "
                     f"again?", "It reached the limit for a page, or got "
                     "lost. Another try costs a few cents a page.",
                     (AGENT, "Let it try again"),
                     (FINE, "K", "Fine as they are")),
        BLANK: (f"{those} pages seem to be blank. Are they?",
                "Blank pages come out white.",
                (BLANK, f"{all_.capitalize()} are blank"),
                (FINE, "K", "None is blank")),
        LOOK: (f"unshelve is not sure about {many} pages. Are they fine?", "",
               (FINE, f"{all_.capitalize()} are fine"), None),
    }[kind]
    one = "Untick what you want to look at by itself."
    answers = [_answer(enter[0], "Enter", enter[1], main=True)]
    if second:
        answers.append(_answer(*second))
    return [
        heading(asks), *_says(f"{why} {one}".strip()),
        _lines(project, number, question, places)
        if kind in (GONE, STRAY, SAME) else
        _grid(project, number, question, places),
        keys(*answers, _answer(EACH, "E", "Look at each one"), _later())]


def _tick(issue: dict, label: str):
    return dmc.Checkbox(
        id={"type": "tick", "of": str(issue.get("id", issue["page"]))},
        checked=True, **{"aria-label": label})


def _lines(project, number, question, places):
    rows = []
    gone = question.kind == GONE
    for issue in question.issues:
        place = places[issue["page"]]
        before, after = word_changes(issue["read"], issue["text"] or "")
        page = find_page(project, issue["page"])
        shown = [] if gone else [html.Img(
            src=page_images.line_address(number, issue, project, page),
            className="print", alt="The printed line")]
        rows.append(html.Tr([
            html.Td(_tick(issue, f"Page {place}: {issue['read']}")),
            html.Td(link(place, f"/book/{number}/page/{place}")),
            html.Td([*shown, html.Div(marked(before))]),
            html.Td(marked(after) or html.Span("(no text)",
                                               className="soft"))]))
    return table([("", "6%"), ("Page", "9%"),
                  ("Was read as" if gone else "Read as", "46%"),
                  ("Was corrected to" if gone else "Would say", "39%")], rows,
                 "small")


def _grid(project, number, question, places):
    cells = []
    for issue in question.issues:
        place = places[issue["page"]]
        page = find_page(project, issue["page"])
        cells.append(html.Figure([
            dmc.Anchor(html.Img(
                src=page_images.address(number, project, page, place,
                                        page_images.SMALL),
                alt=f"Page {place}"), href=f"/book/{number}/page/{place}",
                refresh=False),
            html.Figcaption([_tick(issue, f"Page {place}"), html.Span([
                f"Page {place}", html.Span(", ".join(issue["reasons"]),
                                           className="soft")
                if "reasons" in issue else None])])]))
    return html.Div(cells, className="grid")


# ── The end ───────────────────────────────────────────────────────────────────

def _last(asked: dict):
    if not asked["last"]:
        return None
    return html.P([f"{asked['last']['says']} ",
                   quiet("Take it back", {"type": "answer", "choice": BACK},
                         **{"data-key": "Z"})],
                  className="soft last")


def _none_left(project, number: int, asked: dict, later: int):
    book = shelf.on_the_list(project["input_dir"])
    if later:
        return sheet([
            heading(f"{count(later, 'question')} left for later."),
            keys(key("Enter", "Go through them now",
                     {"type": "answer", "choice": NOW}, main=True),
                 key("B", "Back to the books", href="/")),
            _last(asked)], "Questions", wide=True)
    waiting = sum(i["state"] == WITH_AGENT for i in project["issues"])
    if book and book["state"] != "done":
        says = "The agent goes on with the book by itself."
        from agent.book_queue import load
        if not load()["on"]:
            says = "The agent goes on with the book once you start it."
    elif waiting:
        says = "What you left to the agent waits until one works on the " \
               "book: put it on the list."
    else:
        says = "The files of the book can be made."
    return sheet([
        heading("No questions left."), html.P(says),
        keys(key("Enter", "Back to the books", href="/", main=True),
             key("O", "Open the book", href=f"/book/{number}")),
        _last(asked)], "Questions", wide=True)
