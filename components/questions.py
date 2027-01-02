"""The screen where the user is asked, one question at a time."""
from __future__ import annotations

from pathlib import Path
from textwrap import shorten
from urllib.parse import quote

from dash import html
import dash_mantine_components as dmc

import page_images
from agent import close_ups, new_scans, shelf
from agent.costs import CostError
from components.ui import (count, dollars, heading, in_words, key, keys,
                           link, marked, name_to_copy, quiet, scale, sheet, soft, table,
                           typed)
from config import CLOSE_UPS_SUBDIR
from pipeline.book.corrections import (beside, lines_within, same_print,
                                       word_changes)
from store.book import find_page, read_book
from store.issues import (AGENT, APART, AS_READ, DROP, FINE, FIXED, LEAVE_OUT,
                          OWN, RECOMMENDED, REMOVED, SAID, WITH_AGENT,
                          done_already, line_of, text_of)
from store.questions import (BLANK, DONE, GAP, GONE, LINE, LOOK, PAGE, SAME, STRAY,
                             TWICE, UNFINISHED, Question, open_questions)

# Keys that settle nothing: come back to it, one by one, its new scan or
# close-up, take back
FLAG, EACH, NEW_SCAN, CLOSE_UP, BACK = \
    "flag", "each", "new scan", "close-up", "back"

START = {"book": None, "apart": [], "done": [], "last": None}


def progress(asked: dict | None, number: int) -> dict:
    """How far the user is with the questions of this book: the issues to be
    looked at one by one (*apart*), what is *done*, and what the *last* answer
    settled or flagged for follow-up."""
    return asked if asked and asked["book"] == number \
        else {**START, "book": number}


def questions_of(project: dict, number: int, asked: dict) -> list[Question]:
    """All that are open, those flagged for follow-up at the end."""
    listed = shelf.on_the_list(project["input_dir"])
    # An agent goes through the pages in Review itself
    found = open_questions(project, asked["apart"], review=listed is None)
    return sorted(found, key=lambda q: q.follow_up is not None)


def make(number: int, asked: dict | None):
    folder = shelf.folder(number)
    project, asked = read_book(folder), progress(asked, number)
    found = questions_of(project, number, asked)
    new = [q for q in found if q.follow_up is None]
    if not new:
        return _follow_ups(project, number, asked, found, 0) if found \
            else _none_left(project, number, asked)
    return _ask(project, number, asked, new[0], new[1:], found[len(new):])


def make_follow_up(number: int, asked: dict | None, wanted: str):
    """The questions that the user has flagged for follow-up, or the one with
    the key *wanted*."""
    folder = shelf.folder(number)
    project, asked = read_book(folder), progress(asked, number)
    found = questions_of(project, number, asked)
    flagged = [q for q in found if q.follow_up is not None]
    now = next((q for q in flagged if q.key == wanted), None)
    if now:
        return _ask(project, number, asked, now,
                    [q for q in flagged if q is not now], [])
    if found:
        return _follow_ups(project, number, asked, flagged,
                           len(found) - len(flagged))
    return _none_left(project, number, asked)


def _ask(project, number, asked, now, rest, flagged):
    places = _places(project)
    here = sorted({places[i["page"]] for i in now.issues})
    others = [places[i["page"]] for q in (*rest, *flagged) for i in q.issues]
    at = "Page" if len(here) == 1 else "Pages"
    return html.Div([
        scale(len(places), f"{at} {here[0]}"
              + (f" to {here[-1]}" if len(here) > 1 else "")
              + f" of {len(places)}, and where the other questions are",
              here=here[0], asked=others, href=f"/book/{number}/page/"),
        html.Div([
            _list(project, number, asked, now, rest, flagged, places),
            sheet([_noted(now), *_question(project, number, now, places),
                   _last(asked)], "Question", className="question"),
        ], className="beside"),
    ], className="screen")


def _places(project: dict) -> dict[str, int]:
    return {p["filename"]: i for i, p in enumerate(project["pages"], 1)}


# ── The list beside it ────────────────────────────────────────────────────────

def _list(project, number, asked, now, rest, flagged, places):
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
            *(row(name_of(q, places), len(q.issues)) for q in rest)]),
        html.P(link(f"{_issues(flagged)} flagged for follow-up",
                    f"/book/{number}/follow-up")) if flagged else None])


def _issues(found: list[Question]) -> int:
    return sum(len(question.issues) for question in found)


def name_of(question: Question, places: dict[str, int]) -> str:
    page = places.get(question.issues[0]["page"], 0)
    return {
        GAP: "A page may be missing", TWICE: f"Page {page} scanned twice",
        PAGE: f"Page {page}", LINE: f"A line on page {page}",
        SAME: "The same word in several lines", STRAY: "Stray bits of text",
        GONE: f"An old correction on page {page}",
        DONE: "Nothing left to correct",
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
    if question.kind in (LINE, SAME, STRAY, GONE, DONE):
        make = _line
    return make(project, number, question, issue, page, places[issue["page"]])


def _answer(choice: str, cap: str, label: str, main: bool = False):
    return key(cap, label, {"type": "answer", "choice": choice}, main=main)


def _own(label: str, value: str, **more):
    """A field of the user's own."""
    return dmc.Textarea(
        id={"type": "own", "of": "question"}, value=value, label=label,
        autosize=True, minRows=1, maxRows=6, **more)


def _own_text(value: str, main: bool = False, shown: bool = False):
    """What the line says in the user's words, with its button. While the user
    types, Enter presses that one and not the suggested one. *shown*: there is
    a picture, where the line is highlighted."""
    return html.Div([
        _own("Type the highlighted text yourself" if shown
             else "Type it yourself", value, **{
            "data-enter": ".own-answer", "data-key": "Enter" if main else "T"}),
        key("", "Use my text", {"type": "answer", "choice": OWN}, main=main,
            className="own-answer")], className="own")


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
    done = text and done_already(issue["read"], issue["text"], at, text)
    if done:
        return _done(project, number, question, issue, place, done)
    if text is not None and at is None:
        return _gone(project, number, question, issue, place, text)
    reads = text.lines[at] if text is not None else issue["read"]
    guess = issue["text"]
    print_ = [] if text is None else [html.Img(
        src=page_images.line_address(number, issue, project, page),
        className="print", alt=f"The printed line. It was read as: {reads}")]
    if print_ and beside(text.boxes, at):
        print_.append(soft(
            "This is only about the highlighted text. What is beside it, in "
            "another column, is a line of its own."))
    pieces = [text.lines[i] for i in same_print(text.boxes, at)
              if text.lines[i]] if print_ else []
    if pieces:
        others = " and ".join(f"\u201c{piece}\u201d" for piece in pieces)
        print_.append(html.P(
            f"This print was read in pieces. The text has {others} as well, "
            f"and the question is only about \u201c{reads}\u201d. If you type "
            f"the text yourself, type all that is highlighted: it takes the "
            f"place of the pieces."))
    photo = close_ups.photo_of(project["input_dir"], issue)
    if photo:
        print_.append(html.Figure([html.Img(
            src=page_images.close_up_address(number, issue),
            className="print photo", alt="Your close-up of it"),
            html.Figcaption("Your close-up", className="soft")]))
    why = _read_from_close_up(issue["close_up"]) if issue.get("close_up") \
        else _says(issue["saw"], issue["recommends"])
    if guess is None:
        return [
            heading(f"What does this line on page {place} say?"), *print_,
            html.Div([_row("Read as", reads), _own_text(reads, True, bool(print_))],
                     className="readings"), *why,
            keys(_answer(AS_READ, "K", "Keep as read")),
            _whole(number, place), *_come_back(project, number, question)]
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
                  _own_text(guess or reads, shown=bool(print_))], className="readings"), *why,
        keys(_answer(RECOMMENDED, "Enter", use, main=True),
             _answer(AS_READ, "K", "Keep as read")),
        _whole(number, place), *_come_back(project, number, question)]


def _done(project, number, question, issue, place, why: str) -> list:
    """Something was to be corrected that the page has right by now."""
    return [
        heading(f"There is nothing left to correct on page {place}. Close "
                f"this question?"),
        *_says("It is about an earlier reading of the page. The page was read "
               "again since.", {
            REMOVED: f"\u201c{issue['read']}\u201d was to be removed from the "
                     f"text. It is not in the text any more.",
            SAID: f"A line was to say \u201c{issue['text']}\u201d. It says so "
                  f"now.",
            APART: "It corrected a line that ran across the columns of the "
                   "page. Each column has lines of its own now, and together "
                   "they say what this line was to say."}[why]),
        keys(_answer(DROP, "Enter", "Close the question", main=True)),
        _whole(number, place), *_come_back(project, number, question)]


def _gone(project, number, question, issue, place, text) -> list:
    """What was to be corrected is not there as it was, and the text does not
    say what it should either."""
    wanted = issue["text"]
    before, after = word_changes(issue["read"], wanted or "")
    now = [text.lines[i] for i in lines_within(
        wanted or issue["read"], text.lines)]
    return _beside([
        heading(f"Is page {place} right without this old correction?"),
        *_says("The page was read again, and the line that was corrected came "
               "out differently, so unshelve can't tell where the correction "
               "belongs.",
               "Look for these words on the page. Is something in "
               "\u201cIn the text now\u201d missing or wrong?"
               if now else "Look for these words on the page."),
        html.Div([_row("Read before as", marked(before)),
                  _row("Should say", marked(after) or (
                      "(nothing: it was to be removed)" if wanted == "" else
                      "(no suggestion)")),
                  _row("In the text now", [html.Div(line) for line in now]
                       or "(no line like it)")], className="readings"),
        *([] if wanted is not None else _says(issue["saw"])),
        _own("What the agent should put right, if something is wrong", ""),
        keys(_answer(DROP, "Enter", "The page is right", main=True),
             _answer(AGENT, "G", "Ask the agent to fix it"),
             _repair(number, place)),
        *_come_back(project, number, question),
    ], _pictures(project, number, [place]))


def _read_from_close_up(found: dict) -> list:
    return [html.P(f"Read from your close-up. {found['sure']} {found['why']}")
            if found["settled"] else
            html.P(f"The close-up did not settle it. {found['why']} Take "
                   f"another one, closer or sharper, and save it under the "
                   f"same name.")]


def _gap(project, number, question, issue, page, place) -> list:
    around = [i for i in (place, place + 1) if i <= len(project["pages"])]
    return _beside([
        heading("A page may be missing here. Do you have it?"),
        *_says(issue["saw"], issue["recommends"]),
        *_name_it(project, issue),
        keys(_answer(FINE, "Enter", "Go on without it", main=True),
             _answer(FIXED, "A", "I have added it"),
             _open_rescans(number)),
        *_come_back(project, number, question),
    ], _pictures(project, number, around))


def _name_it(project, issue) -> list:
    """Where the scan of a missing page goes, and under which name."""
    where = html.Code(new_scans.where(project["input_dir"]))
    names = new_scans.names_after(project, issue["page"])
    if not names:
        return [soft("To add it, save its scan in the folder ", where, ", with "
                     "a name that comes right after ",
                     html.Code(issue["page"]), ".")]
    return [soft("To add it, save its scan in the folder ", where, " under "
                 "the first of these names, and the other side of the leaf "
                 "under the second. Keep the ending, such as .jpg."),
            *(html.P(name_to_copy(name)) for name in names)]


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
             _answer(FINE, "K", "Keep both")),
        *_come_back(project, number, question),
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
                 _repair(number, place)),
            *_come_back(project, number, question),
        ], _pictures(project, number, [place]))
    unfinished = question.kind == UNFINISHED
    # The note is for whichever is pressed
    flag = _flag() if question.follow_up is None else None
    return _beside([
        heading(f"The agent did not finish page {place}. Shall it try again?"
                if unfinished else f"Is page {place} fine as it is?"),
        *_says(issue["saw"], None if unfinished else issue["recommends"]),
        _own("A note, if you want to leave one", issue["note"]),
        keys(_answer(AGENT, "Enter", "Let the agent try again",
                     main=True),
             _answer(FINE, "K", "Fine as it is"),
             _repair(number, place), flag) if unfinished else
        keys(_answer(FINE, "Enter", "Fine as it is", main=True),
             _answer(AGENT, "G", "Ask the agent to fix it"),
             _answer(FIXED, "D", "I have repaired it"),
             _repair(number, place), flag),
        *([] if flag else _come_back(project, number, question)),
    ], _pictures(project, number, [place]))


def _doubts(issue: dict) -> str:
    return f"unshelve is not sure about it: {', '.join(issue['reasons'])}."


def _repair(number: int, place: int):
    return key("P", "Open the page", href=f"/book/{number}/page/{place}")


def _flag():
    return key("F", "Flag for follow-up", {"type": "answer", "choice": FLAG},
               className="flag-it")


def _noted(question: Question):
    """That the question is flagged, and what the user noted down then."""
    note = question.follow_up
    return None if note is None else html.P(
        [html.Span("You flagged this for follow-up", className="soft"),
         f": {note}" if note else "."])


def _come_back(project, number: int, question: Question) -> list:
    """To flag the question for follow-up. Once it is: what there is to do
    when the user comes back to it."""
    if question.follow_up is None:
        return [html.Div([dmc.Textarea(
            id={"type": "flag-note", "of": "question"}, autosize=True,
            minRows=1, maxRows=6, label="Note for follow-up, if you want to "
                                        "leave one",
            **{"data-enter": ".flag-it", "data-key": "N"}), _flag()],
            className="own")]
    back = key("B", "Back to the follow-ups", href=f"/book/{number}/follow-up")
    if question.kind == GAP:
        return [keys(back)]
    return [*_close_ups(project, number, [question]),
            *_new_scans(project, number, [question]), keys(back)]


def _close_ups(project, number: int, flagged: list[Question]) -> list:
    """What to do with photos of the lines that these questions are about."""
    lines = close_ups.lines_in_question(
        project, [i for q in flagged for i in q.issues])
    if not lines:
        return []
    try:
        costs = f" Reading one costs up to about " \
                f"{dollars(close_ups.most_for_one())}."
    except CostError:
        costs = ""
    where = html.Code(new_scans.where(project["input_dir"], CLOSE_UPS_SUBDIR))
    one = len(lines) == 1
    return [
        soft("Is the line" if one else "Is a line", " too small or blurred? "
             "Take a close-up photo of it, with a line or two above and "
             "below. Save it in the folder ", where, " under the name given "
             "here, and keep the ending, such as .jpg. A model then reads "
             f"it and suggests what the line says.{costs}"),
        html.P(name_to_copy(close_ups.name_of(lines[0])))
        if len(flagged) == 1 and one else None,
        keys(key("C", "Open the close-ups folder", {
                "type": "open-file", "book": number, "kind": "close-ups"}),
             _answer(CLOSE_UP, "R", "Read the close-up" if one else
                     "Read the close-ups"))]


def _names(project, flagged: list[Question], places: dict[str, int]):
    """What new pictures are to be called, for each page and line."""
    lines = {id(i) for i in close_ups.lines_in_question(
        project, [i for q in flagged for i in q.issues])}
    rows = []
    for q in flagged:
        for issue in q.issues:
            scans = new_scans.names_after(project, issue["page"]) \
                if q.kind == GAP else [Path(issue["page"]).stem]
            at = f"{'After page' if q.kind == GAP else 'Page'} " \
                 f"{places[issue['page']]}" + (
                     f", line {(issue['line'] or 0) + 1}"
                     if id(issue) in lines else "")
            photo = [close_ups.name_of(issue)] if id(issue) in lines else []
            rows.append(html.Tr([
                html.Th(at, scope="row"),
                *(html.Td([html.Div(name_to_copy(name)) for name in names])
                  for names in (photo, scans))]))
    return table([("Names for new pictures", "28%"),
                  ("Close-up of the line", "38%"),
                  ("Scan of the page", "34%")], rows)


def _new_scans(project, number: int, flagged: list[Question]) -> list:
    """What to do with new scans of these pages, or how far they are."""
    from components.book import run_ended, running
    folder, names = project["input_dir"], _pages_of(flagged)
    if says := running(folder):
        return [typed([says]), soft("The pages change here when it is done.")]
    where = html.Code(new_scans.where(folder))
    return [
        *(html.P(html.Mark(said)) for said in run_ended(folder)),
        soft("Scanned the whole page again? Save the scan in the folder ",
             where, " under the name of the old one, and keep its ending.")
        if len(names) == 1 else
        soft("Scanned whole pages again? Save the scans in the folder ",
             where, ", each under the name of the old one, and keep their "
             "endings. All that are new are processed together."),
        html.P(name_to_copy(Path(names[0]).stem))
        if len(flagged) == 1 and len(names) == 1 else None,
        keys(_open_rescans(number),
             _answer(NEW_SCAN, "S", "Process the new scan" if len(names) == 1
                     else "Process the new scans"))]


def _open_rescans(number: int):
    return key("O", "Open the rescans folder", {
        "type": "open-file", "book": number, "kind": "rescans"})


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
        DONE: (f"{those} questions have nothing left to correct. Close "
               f"{all_}?",
               "They are about an earlier reading of these pages. The pages "
               "were read again since, and the text is right there by now.",
               (DROP, f"Close {all_}"), None),
        STRAY: (f"{those} stray bits of text would be removed. Is that right?",
                "They are parts of other lines, or no print at all.",
                (RECOMMENDED, f"Remove {all_}"), (AS_READ, "K", "Keep them")),
        SAME: (f"{those} lines have the same misreading. Correct {all_}?", "",
               (RECOMMENDED, f"Correct {all_}"), (AS_READ, "K", "Keep as read")),
        UNFINISHED: (f"The agent did not finish {many} pages. Shall it try "
                     f"again?", "It reached the limit for a page, or got "
                     "lost. Another try costs a few cents a page.",
                     (AGENT, "Let the agent try again"),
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
        if kind in (DONE, STRAY, SAME) else
        _grid(project, number, question, places),
        keys(*answers, _answer(EACH, "E", "Look at each one")),
        *_come_back(project, number, question)]


def _tick(issue: dict, label: str):
    return dmc.Checkbox(
        id={"type": "tick", "of": str(issue.get("id", issue["page"]))},
        checked=True, **{"aria-label": label})


def _lines(project, number, question, places):
    rows = []
    done = question.kind == DONE
    for issue in question.issues:
        place = places[issue["page"]]
        before, after = word_changes(issue["read"], issue["text"] or "")
        page = find_page(project, issue["page"])
        shown = [] if done else [html.Img(
            src=page_images.line_address(number, issue, project, page),
            className="print", alt="The printed line")]
        rows.append(html.Tr([
            html.Td(_tick(issue, f"Page {place}: {issue['read']}")),
            html.Td(link(place, f"/book/{number}/page/{place}")),
            html.Td([*shown, html.Div(marked(before))]),
            html.Td(marked(after) or html.Span("(no text)",
                                               className="soft"))]))
    return table([("", "6%"), ("Page", "9%"),
                  ("Was read as" if done else "Read as", "46%"),
                  ("Was to say" if done else "Would say", "39%")], rows,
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
    undo = "Undo this answer" if "settled" in asked["last"] else \
        "Remove the flag" if "flagged" in asked["last"] else None
    return html.P([f"{asked['last']['says']} ", quiet(
        undo, {"type": "answer", "choice": BACK}, **{"data-key": "Z"})
        if undo else None], className="soft last")


def _follow_ups(project, number: int, asked: dict, flagged: list[Question],
                new: int):
    """What the user wants to come back to; *new* questions are not answered
    or flagged yet."""
    places = _places(project)
    here = f"/book/{number}/follow-up"
    many = _issues(flagged)
    says = "You have been through all the questions. " if flagged and not new \
        else ""
    return html.Div([
        scale(len(places), "Where the questions for follow-up are", asked=[
            places[i["page"]] for q in flagged for i in q.issues],
            href=f"/book/{number}/page/"),
        sheet([
            html.P(link(shelf.title_of(project), f"/book/{number}")),
            heading(f"{count(many, 'question')} flagged for follow-up."
                    if flagged else "Nothing is flagged for follow-up."),
            html.P(f"{says}The book is finished once "
                   f"{'this one is' if many == 1 else 'these are'} answered "
                   f"too.") if flagged and not new else None,
            table([("Question", "24%"), ("What was found", "34%"),
                   ("Your note", "22%"), ("", "20%")], [html.Tr([
                       html.Th(_named(q, places), scope="row"),
                       html.Td(_found(project, q)), html.Td(q.follow_up or ""),
                       html.Td(quiet("Answer", href=f"{here}/{quote(q.key, '')}",
                                     **{"aria-label": f"Answer: "
                                        f"{_named(q, places)}"}))])
                       for q in flagged]) if flagged else None,
            *([_names(project, flagged, places),
               *_close_ups(project, number, flagged),
               *_new_scans(project, number, flagged)] if flagged else []),
            keys(key("Enter", "Answer the other questions", main=True,
                     href=f"/book/{number}/questions") if new else None,
                 key("B" if new else "Enter", "Back to the books", href="/",
                     main=not new)),
            _last(asked)], "Follow-ups", wide=True)], className="screen")


def _named(question: Question, places: dict[str, int]) -> str:
    """Its name, with the pages where that does not tell them."""
    at = sorted({places[i["page"]] for i in question.issues})
    if not question.together and question.kind != GAP:
        return name_of(question, places)
    listed = ", ".join(map(str, at[:5])) + "…" * (len(at) > 5)
    return f"{name_of(question, places)}: " \
           f"page{'s' * (len(at) > 1)} {listed}"


def _pages_of(questions: list[Question]) -> list[str]:
    return list(dict.fromkeys(i["page"] for q in questions for i in q.issues))


def _found(project, question: Question) -> list:
    issue = question.issues[0]
    says = _doubts(issue) if "reasons" in issue else \
        f"Read as: {issue['read']}" if issue["read"] else issue["saw"]
    new = sum(new_scans.in_use(project["input_dir"], name)
              for name in _pages_of([question]))
    if issue.get("close_up"):
        return [shorten(says, 160, placeholder=" …"), html.Div(
            f"Your close-up says: {issue['text']}"
            if issue["close_up"]["settled"] else
            "The close-up did not settle it.", dir="auto",
            className="new-scan")]
    return [shorten(says, 160, placeholder=" …"), html.Div(
        "It has a new scan now." if len(question.issues) == 1 else
        f"{count(new, 'page')} with a new scan now.", className="new-scan")
        if new else None]


def _none_left(project, number: int, asked: dict):
    book = shelf.on_the_list(project["input_dir"])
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
