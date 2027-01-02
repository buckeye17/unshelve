"""What is put to the user, as they are asked: alike issues together, so that
one answer settles them, and everything else one by one."""
from __future__ import annotations

import re
from typing import NamedTuple

from pipeline.book.corrections import word_changes
from pipeline.book.review import all_reasons, book_facts, open_reasons
from store import issues
from store.issues import (AGENT, DROP, FINE, FIXED, LEAVE_OUT, OPEN, OWN,
                          RECOMMENDED, UNSHELVE)

# How the web app shows a question
LINE, PAGE, GAP, TWICE = "line", "page", "gap", "twice"
STRAY, SAME, UNFINISHED = "stray", "same", "unfinished"
# The line that a correction is for is not there any more: the page needs the
# correction no longer, or that can't be told
DONE, GONE = "done", "gone"
BLANK, LOOK = "blank", "look"
TOGETHER = (DONE, STRAY, SAME, UNFINISHED, BLANK, LOOK)

# In which order they are asked: first what may change the pages of the book
_ORDER = (GAP, TWICE, PAGE, LINE, GONE, SAME, STRAY, UNFINISHED, BLANK, LOOK,
          DONE)

_NOT_DONE = re.compile(r"unshelve's agent did not finish (.+?)(?: this page)?: ")
_POSSIBLE_BLANK = "possible blank"


class Question(NamedTuple):
    key: str            # stays the same for as long as it is open
    kind: str
    issues: list[dict]  # for BLANK and LOOK {"page": file name, "reasons"}
    # What the user noted down when they flagged it; None: it is not flagged
    follow_up: str | None = None

    @property
    def together(self) -> bool:
        return self.kind in TOGETHER

    @property
    def suggested(self) -> str:
        """The answer that Enter gives."""
        return {GAP: FINE, TWICE: LEAVE_OUT, PAGE: FINE, SAME: RECOMMENDED,
                STRAY: RECOMMENDED, GONE: DROP, DONE: DROP, UNFINISHED: AGENT,
                BLANK: BLANK, LOOK: FINE}.get(self.kind) or (
                    OWN if self.issues[0]["text"] is None else RECOMMENDED)


def open_questions(project: dict, apart=(), review: bool = False,
                   ) -> list[Question]:
    """The questions of a book in the order they are asked. The issues whose
    numbers are in *apart*, and the pages whose names are, are asked one by
    one. With *review* also the pages in Review, which is for books that no
    agent looks after. Those flagged for follow-up are questions of their own,
    together only where they were flagged with the same note."""
    apart = set(apart)
    groups: dict[tuple, list[dict]] = {}
    for issue in issues.unsettled(project):
        if issue["state"] == OPEN:
            kind, same = _kind(project, issue)
            if issue["id"] in apart and kind in TOGETHER:
                kind, same = PAGE if issue["kind"] == "page" else LINE, None
            if kind not in TOGETHER:
                same = issue["id"]
            groups.setdefault((kind, same, issue["follow_up"]), []).append(issue)
    # A change that only one line needs is a question about that line
    for (kind, same, note), found in list(groups.items()):
        if kind == SAME and len(found) == 1:
            del groups[kind, same, note]
            groups[LINE, found[0]["id"], note] = found
    if review:
        for page in _in_review(project):
            kind = BLANK if _POSSIBLE_BLANK in page["reasons"] else LOOK
            same = page["page"] if page["page"] in apart else None
            groups.setdefault((kind, same, page["follow_up"]), []).append(page)
    return sorted((Question(_key(kind, found), kind, found, note)
                   for (kind, _, note), found in groups.items()),
                  key=lambda q: _ORDER.index(q.kind))


def _kind(project: dict, issue: dict) -> tuple[str, object]:
    """Its kind, and what the issues of that kind that belong with it share."""
    if issue["kind"] == "missing scan":
        return GAP, None
    if issue["kind"] == "duplicate scan":
        return TWICE, None
    if issue["kind"] == "page":
        return (UNFINISHED if _NOT_DONE.match(issue["saw"]) else PAGE), None
    gone = _gone(project, issue)
    if gone:
        return gone, None
    if issue["text"] == "":
        return STRAY, None
    if issue["text"] is not None and issue["by"] != UNSHELVE:
        before, after = word_changes(issue["read"], issue["text"])
        changed = tuple(" ".join(words for words, differs in line if differs)
                        for line in (before, after))
        if all(changed):
            return SAME, changed
    return LINE, None


def _gone(project: dict, issue: dict) -> str | None:
    """DONE, GONE, or None for a line that is there to be corrected."""
    try:
        text = issues.text_of(project, issue["page"])
    except (OSError, KeyError, ValueError):
        return None
    if text is None:
        return None
    line = issues.line_of(issue, text)
    if issues.done_already(issue["read"], issue["text"], line, text):
        return DONE
    return GONE if line is None else None


def _in_review(project: dict) -> list[dict]:
    facts = book_facts(project["pages"])
    # Those with an issue are asked about already
    asked = {issue["page"] for issue in issues.unsettled(project)
             if issue["kind"] != "text"}
    return [{"page": page["filename"], "reasons": reasons,
             "follow_up": page.get("follow_up")}
            for page in project["pages"] if page["filename"] not in asked
            and not page.get("is_blank")
            and (reasons := open_reasons(page, facts))]


def _key(kind: str, found: list[dict]) -> str:
    first = found[0]
    return f"{kind}-{first.get('id', first['page'])}"


def unfinished_work(issue: dict) -> str:
    """What the agent did not get done, as in "proofreading"."""
    found = _NOT_DONE.match(issue["saw"])
    return found[1] if found else "this page"


# ── Coming back to it ─────────────────────────────────────────────────────────

def flag(folder, names: list, note: str | None) -> None:
    """Flag for follow-up the issues with these numbers, and the pages in
    Review with these names, or with None take the flag away. They stay open:
    the book still waits for an answer."""
    from store import book
    note = note if note is None else " ".join(note.split())
    with book.change(folder) as project:
        for name in names:
            found = issues.find_issue(project, name) \
                if isinstance(name, int) else book.find_page(project, name)
            found["follow_up"] = note


# ── Answering ─────────────────────────────────────────────────────────────────

def settle(folder, question: Question, choice: str, chosen=None,
           text: str = "") -> list:
    """Give one answer to all the issues of a question, or to those *chosen*
    (their numbers, or the names of pages in Review). Returns what was
    settled, for take_back."""
    done: list = []
    for issue in question.issues:
        name = issue.get("id", issue["page"])
        if chosen is not None and name not in chosen:
            continue
        if question.kind in (BLANK, LOOK):
            _settle_page(folder, issue["page"], choice)
        else:
            note = text
            if question.kind == UNFINISHED and choice == AGENT and not text:
                note = f"Finish {unfinished_work(issue)}."
            issues.answer(folder, issue["id"], choice, note)
        done.append(name)
    return done


def _settle_page(folder, filename: str, choice: str) -> None:
    from store import book
    if choice == BLANK:
        book.set_blank(folder, [filename], True)
        return
    if choice not in (FINE, FIXED):
        raise issues.IssueError(f"{choice!r} is no answer about a page.")
    project = book.read_book(folder)
    page = book.find_page(project, filename)
    book.set_reviewed(folder, filename,
                      all_reasons(page, book_facts(project["pages"])))


def take_back(folder, settled: list) -> None:
    """Ask again what settle has settled."""
    from store import book
    for name in settled:
        if isinstance(name, int):
            issue = issues.find_issue(book.read_book(folder), name)
            if issue["answer"] == issues.LEFT_OUT:
                book.set_left_out(folder, issue["page"], False)
            issues.reopen(folder, name)
        else:
            book.set_blank(folder, [name], False)
            book.set_reviewed(folder, name, [])
