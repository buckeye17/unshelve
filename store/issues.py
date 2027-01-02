"""Issues: what somebody found wrong with a book and only the user can settle.

An agent raises one when it is not sure, or not allowed to decide. The web app
shows them with the finder's recommendation, and the user's answer is carried
out and kept here. Corrections to the text live here too, because one kind of
issue is about them: what a printed line says. unshelve raises that kind
itself when it can't tell, after processing a page again, whether an earlier
correction still fits.

No book is exported while an issue is open (exporters.run).
"""
from __future__ import annotations

from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

from config import CACHE_DIR_NAME, PROJECT_FILE_NAME
from pipeline.book.corrections import (PageText, covers, find_line,
                                       has_line_like, is_read_apart,
                                       page_text, same_print)
from pipeline.book.notation import same_reading, together
from store import lock
from store.book import (BookError, _accept_reasons, _leave_out, change,
                        find_page, read_book)
from store.cache import ImageCache

KINDS = ("text", "page", "missing scan", "duplicate scan")
OPEN, WITH_AGENT, SETTLED = "open", "agent", "settled"

# What a second model writes for print that it can't make out
UNREADABLE = "[?]"

# What the user can answer. "text": the recommended text, a text of their own,
# as it was read, or (when the line is gone) nothing. The others: it is fine
# as it is, it has been put right, leave the page out, let the agent do it.
RECOMMENDED, OWN, AS_READ, DROP = "recommended", "own", "as read", "drop"
FINE, FIXED, LEAVE_OUT, AGENT = "fine", "fixed", "leave out", "agent"


class IssueError(BookError):
    """The issue doesn't allow this. The text says why."""


# ── Looking ───────────────────────────────────────────────────────────────────

def unsettled(project: dict) -> list[dict]:
    """The issues that keep the book from being exported, in page order."""
    place = {p["filename"]: i for i, p in enumerate(project["pages"])}
    return sorted((i for i in project.get("issues") or []
                   if i["state"] != SETTLED),
                  key=lambda i: (place.get(i["page"], 0), i["line"] or 0,
                                 i["id"]))


def find_issue(project: dict, number: int) -> dict:
    for issue in project.get("issues") or []:
        if issue["id"] == number:
            return issue
    raise IssueError(f"There is no issue #{number}.")


def held_back(project: dict) -> str | None:
    """Why the book can't be exported, for the user or an agent."""
    waiting = unsettled(project)
    if not waiting:
        return None
    place = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    pages = list(dict.fromkeys(f"p.{place.get(i['page'], '?')}"
                               for i in waiting))
    listed = ", ".join(pages[:10]) + (
        f" and {len(pages) - 10} more" if len(pages) > 10 else "")
    return (f"{len(waiting)} raised issue(s) are not settled yet: {listed}. "
            f"The web app asks about them one by one.")


def text_of(project: dict, filename: str) -> PageText | None:
    """The page's printed lines with their corrections; None when its text
    has not been read, or by an engine that gives no lines."""
    ocr = ImageCache(Path(project["input_dir"]) / CACHE_DIR_NAME) \
        .load_ocr(filename)
    return page_text(ocr, find_page(project, filename)["corrections"]) \
        if ocr else None


def line_of(issue: dict, text: PageText | None) -> int | None:
    """Which printed line a text issue is about, as the page is now."""
    if text is None or issue.get("read") is None:
        return None
    return find_line(text.raw, issue["read"], issue.get("text"),
                     issue.get("line"))


# Why a page needs a correction no longer: its line is not there any more, the
# text says it already, or columns that were one line are read apart
REMOVED, SAID, APART = "removed", "said", "apart"


def done_already(read: str, text: str | None, line: int | None,
                 page: PageText) -> str | None:
    """Why the line that was read as *read* needs no correction to *text* any
    more, as the page is now; None when it may. *line*: where it is now."""
    if text is None:
        return None
    if line is not None and page.lines[line] == text != read:
        return SAID
    if text and is_read_apart(text, page.lines, page.boxes):
        return APART
    if line is None and not text and not has_line_like(page.raw, read):
        return REMOVED
    if line is None and text and text in page.lines:
        return SAID
    return None


# ── Raising ───────────────────────────────────────────────────────────────────

def raise_issue(input_dir, filename: str, kind: str, saw: str,
                recommends: str = "", **details) -> dict:
    """Put a problem to the user. *details* are the further fields of
    store.project.Issue. Returns the issue."""
    if kind not in KINDS:
        raise IssueError(f"An issue is one of: {', '.join(KINDS)}.")
    with change(input_dir) as project:
        find_page(project, filename)
        return _add(project, filename, kind, saw, recommends, **details)


def _add(project: dict, filename: str, kind: str, saw: str,
         recommends: str = "", **details) -> dict:
    issues = project.setdefault("issues", [])
    issue = {"id": max((i["id"] for i in issues), default=0) + 1,
             "page": filename, "kind": kind, "saw": saw,
             "recommends": recommends, "by": lock.holder_name, "at": _now(),
             "state": OPEN, "answer": "", "note": "", "settled_at": None,
             "follow_up": None,
             "read": None, "line": None, "text": None, "close_up": None,
             "scans": len(project["pages"]), **details}
    issues.append(issue)
    return issue


# ── Settling ──────────────────────────────────────────────────────────────────

def answer(input_dir, number: int, choice: str, text: str = "") -> dict:
    """Carry out what the user decided about an issue. *text* is their own
    reading of the line, or a note. Returns the project."""
    text = " ".join(text.split())
    with change(input_dir) as project:
        issue = find_issue(project, number)
        if issue["state"] == SETTLED:
            raise IssueError("This issue is settled already.")
        if issue["kind"] == "text" and choice != AGENT:
            _answer_text(project, issue, choice, text)
            return project
        issue["note"] = text
        if choice == AGENT:
            issue.update(state=WITH_AGENT, answer="Left to the agent")
        elif choice == FINE:
            from pipeline.book.review import all_reasons, book_facts
            page = find_page(project, issue["page"])
            _accept_reasons(page, all_reasons(page,
                                              book_facts(project["pages"])))
            _settle(issue, _FINE[issue["kind"]])
        elif choice == FIXED:
            _settle(issue, "Put right")
        elif choice == LEAVE_OUT:
            _leave_out(project, issue["page"], True)
            _settle(issue, LEFT_OUT)
        else:
            raise IssueError(f"{choice!r} is no answer to this issue.")
    return project


LEFT_OUT = "The page is left out"
_FINE = {"page": "Fine as it is", "missing scan": "Going on without it",
         "duplicate scan": "This page stays"}


def _answer_text(project: dict, issue: dict, choice: str, own: str) -> None:
    if choice == DROP:
        _settle(issue, "Dropped")
        return
    page = text_of(project, issue["page"])
    at = line_of(issue, page)
    if page and at is None:
        raise IssueError("This line is no longer on the page.")
    # Not read again yet: the line as it was
    read, line = (page.raw[at], at) if page else (issue["read"], issue["line"])
    if choice == RECOMMENDED and issue["text"] is not None:
        says, how = issue["text"], "As recommended"
    elif choice == OWN and own:
        says, how = own, "Your own text"
    elif choice == AS_READ:
        says, how = read, "Right as it was read"
    else:
        raise IssueError("Enter what the line says.")
    settled = {line: (read, says)}
    if page and says and choice != AS_READ:
        # The other pieces of the same print would say it a second time
        for piece in same_print(page.boxes, line):
            if page.lines[piece] == says:
                settled[line] = (read, "")
            elif covers(says, page.lines[piece]):
                settled[piece] = (page.raw[piece], "")
    for at_, (was, becomes) in settled.items():
        _put(project, issue["page"], page, {
            "read": was, "text": becomes, "line": at_,
            "by": lock.holder_name, "by_user": True, "issue": issue["id"]})
    _settle(issue, f"{how}: {says or '(no text)'}")


def reopen(input_dir, number: int) -> dict:
    """Ask again about a settled issue, taking back the text it settled.
    Returns the project."""
    with change(input_dir) as project:
        issue = find_issue(project, number)
        _reopen(issue)
        page = find_page(project, issue["page"])
        page["corrections"] = [c for c in page["corrections"]
                               if c.get("issue") != number]
    return project


def _reopen(issue: dict) -> None:
    issue.update(state=OPEN, answer="", settled_at=None)


def close(input_dir, number: int, how: str) -> dict:
    """An agent has done what the issue is about, or takes it back. Returns
    the issue."""
    with change(input_dir) as project:
        issue = find_issue(project, number)
        if issue["state"] == SETTLED:
            raise IssueError(f"Issue #{number} is settled already: "
                             f"{issue['answer']}.")
        if issue["by"] == UNSHELVE and issue["state"] == OPEN:
            raise IssueError(f"Issue #{number} is about an earlier decision, "
                             f"which is for the user.")
        _settle(issue, how)
    return issue


class Reading(NamedTuple):
    """What became of a printed line that a second model has read."""
    says: str
    same: bool          # as the first one
    changed: bool       # the text of the page is another one now


# How much a reading must have in common with what the text recognition or the
# first model made of the line, and how much more than with the lines above and
# below. The 282 readings of Greek, Hebrew and jumbled lines that differed from
# the first model's had 0.43 or more in common, other lines mostly under 0.3.
_ALIKE, _MORE_ALIKE = 0.4, 0.1


def _is_of_line(reading: str, page: PageText, line: int,
                first: str | None) -> bool:
    """Whether it can be this line: not another one, or two in one."""
    def alike(other: str) -> float:
        return SequenceMatcher(None, reading.lower(), other.lower(),
                               autojunk=False).ratio()
    near = max((alike(page.raw[k]) for k in (line - 1, line + 1)
                if 0 <= k < len(page.raw)), default=0.0)
    return max(alike(page.raw[line]), alike(first or "")) \
        >= max(_ALIKE, near + _MORE_ALIKE)


def _not_usable(second: str, page: PageText, line: int,
                first: str | None) -> str:
    """Why the second reading can't stand, or nothing."""
    if UNREADABLE in second or not second:
        return "A second model could not make out all of this line either."
    if not _is_of_line(second, page, line, first):
        return (f"A second model read something else, which may not be this "
                f"line: {second}")
    return ""


def second_reading(input_dir, number: int, line: int, second: str,
                   ) -> Reading | None:
    """A stronger model has read the printed *line* (counted from 0) that this
    issue is about, without knowing what the issue recommends. Its reading
    settles the issue, as an agent's correction does, whether or not the first
    model read the same. None where the user is still asked."""
    with change(input_dir) as project:
        issue = find_issue(project, number)
        page = text_of(project, issue["page"])
        if issue["state"] != OPEN or page is None or line >= len(page.raw):
            return None
        settled = page.used.get(line)
        if settled and settled["by_user"]:
            return None
        first, before = issue["text"], page.lines[line]
        same = first is not None and same_reading(first, second)
        if not same:
            if why := _not_usable(second, page, line, first):
                issue["saw"] += f" ({why})"
                return None
            if same_reading(second, before):
                if first is None:       # it may be about something else
                    issue["saw"] += (" (A second model read the line as it "
                                     "is already.)")
                    return None
                _settle(issue, f"Right as it is, as a stronger model read it. "
                               f"The first model read: {first}")
                return Reading(before, False, False)
        says = together(first, second) if same else second
        _put(project, issue["page"], page, {
            "read": page.raw[line], "text": says, "line": line,
            "by": lock.holder_name, "by_user": False, "issue": number}, line)
        _settle(issue, f"Two models read the same: {says}" if same else
                f"As a stronger model read it: {says}" + (
                    f". The first model read: {first}" if first else ""))
        return Reading(says, same, True)


def second_reading_of_correction(input_dir, filename: str, line: int,
                                 first: str, second: str) -> Reading | None:
    """The same for a line that an agent has corrected to *first* without
    asking. Where the second reading can't stand, the user is asked."""
    with change(input_dir) as project:
        page = text_of(project, filename)
        used = page.used.get(line) if page else None
        if not used or used["by_user"] or used["text"] != first:
            return None                         # changed in the meantime
        if same_reading(first, second):
            return Reading(first, True, False)
        if why := _not_usable(second, page, line, first):
            _add(project, filename, "text",
                 f"An agent has corrected this line. {why}",
                 "Compare the line with the print.", read=page.raw[line],
                 line=line, text=first)
            return None
        _put(project, filename, page, {
            "read": page.raw[line], "text": second, "line": line,
            "by": lock.holder_name, "by_user": False, "issue": None}, line)
        return Reading(second, False, True)


# From here on a reading is taken for a neighbour of the line, if that is more
# like it. Garbled lines have little in common with what they say
_NEIGHBOUR = 0.6


def read_from_close_up(input_dir, number: int, says: str,
                       close_up: dict) -> str | None:
    """What a model read on the user's own photo of a line is the suggestion
    from now on. The user still decides. *close_up*: as store.project.CloseUp.
    None where it did not read the line; then the question says why."""
    with change(input_dir) as project:
        issue = find_issue(project, number)
        page = text_of(project, issue["page"])
        line = line_of(issue, page)
        if issue["state"] != OPEN or line is None:
            return None
        found = [SequenceMatcher(None, says.lower(), page.raw[k].lower(),
                                 autojunk=False).ratio()
                 if 0 <= k < len(page.raw) else 0.0
                 for k in (line, line - 1, line + 1)]
        wrong = f"It could not make out all of it, and read: {says}" \
            if UNREADABLE in says else \
            f"It seems to have read another line: {says}" \
            if max(found[1:]) >= _NEIGHBOUR and max(found) != found[0] else ""
        issue["close_up"] = {
            **close_up, "settled": not wrong,
            "why": " ".join(filter(None, (wrong, close_up["why"])))}
        if wrong:
            return None
        issue["text"] = says
        return says


def hand_back(input_dir, number: int, why: str) -> None:
    """The agent did not get done what the user left to it: ask again."""
    with change(input_dir) as project:
        issue = find_issue(project, number)
        _reopen(issue)
        issue["follow_up"] = None       # the user has not seen it like this
        issue["saw"] += f" (You left this to the agent, but {why}.)"


def settle_for_page(project: dict, filename: str, kinds, how: str) -> None:
    """Issues that a decision about the whole page has settled."""
    for issue in unsettled(project):
        if issue["page"] == filename and issue["kind"] in kinds:
            _settle(issue, how)


def _settle(issue: dict, how: str) -> None:
    issue.update(state=SETTLED, answer=how, settled_at=_now())


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ── Corrections ───────────────────────────────────────────────────────────────

def correct_line(input_dir, filename: str, line: int, says: str | None) -> dict:
    """Correct a printed line (counted from 0) of a page whose text has been
    read, or with None take the correction back. Returns the project. Raises
    IssueError where the user has settled the line."""
    with change(input_dir) as project:
        page = text_of(project, filename)
        if page is None or not 0 <= line < len(page.raw):
            raise IssueError("There is no such line on the page.")
        settled = page.used.get(line)
        if settled and settled["by_user"]:
            raise IssueError(f"The user has settled this line. It says: "
                             f"{settled['text']}")
        _put(project, filename, page, None if says is None else {
            "read": page.raw[line], "text": says, "line": line,
            "by": lock.holder_name, "by_user": False, "issue": None}, line)
    return project


def undo_correction(input_dir, filename: str, correction: dict) -> dict:
    """The user takes a correction back, whoever made it. The issue it settled
    is asked again. Returns the project."""
    with change(input_dir) as project:
        page = find_page(project, filename)
        if correction in page["corrections"]:
            for issue in project["issues"]:
                if issue["id"] == correction.get("issue"):
                    _reopen(issue)
        page["corrections"] = [c for c in page["corrections"]
                               if c != correction]
    return project


def _put(project: dict, filename: str, text: PageText | None,
         correction: dict | None, line: int | None = None) -> None:
    """Make *correction* the only one of its line."""
    line = correction["line"] if correction else line
    page = find_page(project, filename)
    earlier = text.used.get(line) if text else next(
        (c for c in page["corrections"] if correction
         and (c["read"], c["line"]) == (correction["read"], line)), None)
    page["corrections"] = [c for c in page["corrections"] if c is not earlier]
    if correction and (correction["by_user"]
                       or correction["text"] != correction["read"]):
        page["corrections"].append(correction)


# ── After the text was read again ─────────────────────────────────────────────

UNSHELVE = "unshelve"


def check_texts(input_dir, filenames: list[str]) -> list[dict]:
    """Ask the user about the corrections that no longer clearly fit the text
    of these pages, and settle the text issues that the new reading has
    answered. Returns the issues that were raised."""
    if not (Path(input_dir) / PROJECT_FILE_NAME).exists():
        return []
    project = read_book(input_dir)
    about = {i["page"] for i in unsettled(project) if i["kind"] == "text"}
    wanted = [p["filename"] for p in project["pages"]
              if p["filename"] in set(filenames)
              and (p["corrections"] or p["filename"] in about)]
    if not any(any(_doubts(project, name)) for name in wanted):
        return []
    raised = []
    with change(input_dir, "checking the corrections") as project:
        for name in wanted:
            doubtful, answered, needless = _doubts(project, name)
            for issue in answered:
                _settle(issue, "Read correctly since")
            page = find_page(project, name)
            page["corrections"] = [c for c in page["corrections"]
                                   if not any(c is n for n in needless)]
            for correction, line in doubtful:
                page["corrections"] = [c for c in page["corrections"]
                                       if c is not correction]
                raised.append(_ask_again(project, name, correction, line))
    return raised


def _doubts(project: dict, filename: str):
    """(doubtful corrections with their lines, open issues now answered,
    corrections that are not needed any more)"""
    page = text_of(project, filename)
    if page is None:
        return [], [], []
    answered = [
        issue for issue in unsettled(project)
        if issue["page"] == filename and issue["kind"] == "text"
        and (why := done_already(issue["read"], issue["text"],
                                 line_of(issue, page), page))
        and (why == SAID or issue["follow_up"] is None)]
    ask, needless = [], []
    for correction, line in page.doubtful:
        if done_already(correction["read"], correction["text"], line, page):
            needless.append(correction)
        else:
            ask.append((correction, line))
    return ask, answered, needless


def _ask_again(project: dict, filename: str, correction: dict,
               line: int | None) -> dict:
    page = text_of(project, filename)
    whose = "You settled" if correction["by_user"] else "It was corrected"
    saw = (f"The page was processed again, and this line is read differently "
           f"now. {whose} before: {correction['text']}" if line is not None else
           f"The page was processed again, and the line that was read as "
           f"\u201c{correction['read']}\u201d is not on it any more. {whose} "
           f"before: {correction['text']}")
    fields = {"saw": saw, "text": correction["text"], "line": line,
              "read": page.raw[line] if line is not None
              else correction["read"]}
    earlier = next((i for i in project["issues"]
                    if i["id"] == correction["issue"]), None)
    if earlier:
        earlier.update(state=OPEN, answer="", settled_at=None, by=UNSHELVE,
                       at=_now(), follow_up=None, **fields)
        return earlier
    return _add(project, filename, "text", fields.pop("saw"),
                **{**fields, "by": UNSHELVE})
