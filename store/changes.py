"""What was changed about a book, as it stands now: each change with its reason,
and how to take it back. The changes are read from the book itself, so what was
taken back or done anew is not among them; the reasons come from the journal."""
from __future__ import annotations

import re
from typing import NamedTuple

from store import issues, journal
from store.book import (BookError, find_page, read_book, set_blank,
                        set_left_out, set_line_roles, set_outline,
                        set_pictures)

# For the user to choose from
TEXT, STRUCTURE, PAGES, YOURS = "text", "structure", "pages", "yours"

_STEPS = {"orientation": "Turned", "deskew": "Straightened",
          "crop": "Cropped", "margin": "New margins"}
_ROLES = {"heading": "a heading", "quote": "a quotation", "note": "a footnote",
          "skip": "left out of the text", "text": "running text"}


class Change(NamedTuple):
    key: str                    # names it, for take_back
    sort: str
    page: str | None            # file name; None: the whole book
    says: str                   # what was changed, in words
    why: str = ""
    before: str | None = None   # for a line of text: how it was read, and
    after: str | None = None    # what it says now


def found(folder, project: dict | None = None) -> list[Change]:
    """All of them, in the order of the pages; those of the whole book first."""
    project = project or read_book(folder)
    reasons = _Reasons(folder)
    changes = []
    if project.get("outline") is not None:
        count = len(project["outline"])
        changes.append(Change(
            "outline", STRUCTURE, None,
            f"Set {count} chapter{'s' * (count != 1)}",
            reasons.of_book("set ", " chapters")))
    asked = _asked(project)
    for page in project["pages"]:
        changes += _of_page(page, reasons)
        changes += asked.get(page["filename"], [])
    return changes


def _of_page(page: dict, reasons: "_Reasons"):
    name = page["filename"]
    for flag, says, words in (("is_blank", "Marked as a blank page",
                               "marked as blank"),
                              ("left_out", "Left out of the book", "left out")):
        if page.get(flag):
            why = reasons.of(name, words)
            yield Change(f"{flag}|{name}", PAGES if why else YOURS, name, says,
                         why or "")
    for stage, entry in (page.get("transforms") or {}).items():
        if not entry or not entry.get("enabled", True) or not (
                entry.get("tool_override") or entry.get("manual_override")
                and not entry.get("from_settings")):
            continue
        why = reasons.of(name, f", {stage}: ")
        says = f"{_STEPS.get(stage, stage.capitalize())} by hand"
        if not entry.get("manual_override"):
            says = f"Another tool for the step {stage}"
        yield Change(f"stage|{name}|{stage}", PAGES if why else YOURS, name,
                     says, why or "")
    if page.get("pictures") is not None:
        count = len(page["pictures"]["boxes"])
        yield Change(f"pictures|{name}", STRUCTURE, name,
                     f"{count} picture{'s' * (count != 1)} on the page"
                     if count else "No picture on the page",
                     reasons.of(name, ", pictures: ") or "")
    for role, first, last, read in _passages(page.get("roles") or []):
        lines = f"Line {first + 1} is" if first == last else \
            f"Lines {first + 1} to {last + 1} are"
        yield Change(f"role|{name}|{first}|{last}", STRUCTURE, name,
                     f"{lines} {_ROLES[role]}: {read}",
                     reasons.of_lines(name, role, first, last) or "")
    for correction in page.get("corrections") or []:
        # What answers a question is listed as that answer
        if correction["by_user"] and correction.get("issue"):
            continue
        same = correction["read"] == correction["text"]
        if same and not correction["by_user"]:
            continue
        yield Change(
            f"text|{name}|{correction['line']}|{correction['read']}",
            YOURS if correction["by_user"] else TEXT, name,
            "Right as it was read" if same else "Corrected",
            reasons.of_text(name, correction) or "",
            correction["read"], correction["text"])


def _passages(roles: list[dict]):
    """(role, first line, last line, how it begins) of lines that follow each
    other and are the same."""
    entries = sorted(roles, key=lambda entry: entry["line"])
    while entries:
        first = last = entries.pop(0)
        while entries and entries[0]["role"] == first["role"] \
                and entries[0]["line"] == last["line"] + 1:
            last = entries.pop(0)
        yield first["role"], first["line"], last["line"], first["read"]


# How store.issues words what the user has answered
_ANSWERS = ("As recommended: ", "Your own text: ", "Right as it was read: ",
            "Fine as it is", "Going on without it", "This page stays",
            "Put right", "Dropped")


def _asked(project: dict) -> dict[str, list[Change]]:
    """The questions that the user has settled, by page."""
    answered: dict[str, list[Change]] = {}
    for issue in project.get("issues") or []:
        if issue["state"] != issues.SETTLED \
                or not issue["answer"].startswith(_ANSWERS):
            continue
        text = issue["kind"] == "text" and issue["answer"] != "Dropped" \
            and issue["answer"].split(": ", 1)[-1]
        if text == "(no text)":
            text = ""
        answered.setdefault(issue["page"], []).append(Change(
            f"issue|{issue['id']}", YOURS, issue["page"],
            issue["answer"].split(": ")[0], issue["saw"],
            None if text is False else issue["read"],
            None if text is False else text))
    return answered


def take_back(folder, key: str) -> None:
    """Undo one change. Raises BookError when it is not there any more, and
    what processing the page again raises."""
    what, *names = key.split("|", 3 if key.startswith("text|") else -1)
    if what == "outline":
        set_outline(folder, None)
    elif what == "issue":
        issues.reopen(folder, int(names[0]))
    elif what == "is_blank":
        set_blank(folder, names, False)
    elif what == "left_out":
        set_left_out(folder, names[0], False)
    elif what == "pictures":
        set_pictures(folder, names[0], None)
    elif what == "stage":
        from pipeline.edits import reset_stage
        reset_stage(folder, *names)
    elif what == "text":
        name, line, read = names
        page = find_page(read_book(folder), name)
        correction = next((c for c in page["corrections"]
                           if c["line"] == int(line) and c["read"] == read),
                          None)
        if correction is None:
            raise BookError("This correction is not there any more.")
        issues.undo_correction(folder, name, correction)
    elif what == "role":
        _take_roles_back(folder, names[0], int(names[1]), int(names[2]))
    else:
        raise BookError("There is no such change.")


def _take_roles_back(folder, name: str, first: int, last: int) -> None:
    project = read_book(folder)
    text = issues.text_of(project, name)
    if text is None:
        raise BookError("The text of this page has not been read again yet.")
    from pipeline.book.corrections import find_line
    lines = [at for entry in find_page(project, name)["roles"]
             if first <= entry["line"] <= last
             and (at := find_line(text.raw, entry["read"], None,
                                  entry["line"])) is not None]
    set_line_roles(folder, name, text.raw, lines, None)


# ── The reasons ───────────────────────────────────────────────────────────────

_LINES = re.compile(r"^p\.\d+, line ([\d,-]+): (.*)$", re.DOTALL)
_WORDS = re.compile("^\u201c(.*)\u201d corrected to \u201c(.*)\u201d$",
                    re.DOTALL)
_WHOLE = re.compile("^corrected to \u201c(.*)\u201d$", re.DOTALL)
_MOST_REASONS = 3       # for one line that was corrected in several places


class _Reasons:
    """What the journal says, newest first."""

    def __init__(self, folder) -> None:
        self.book: list[dict] = []
        self.pages: dict[str, list[dict]] = {}
        for entry in reversed(journal.entries(folder)):
            if entry.get("pages"):
                for name in entry["pages"]:
                    self.pages.setdefault(name, []).append(entry)
            else:
                self.book.append(entry)

    def of_book(self, starts: str, ends: str) -> str:
        return next((entry.get("why", "") for entry in self.book
                     if entry["did"].startswith(starts)
                     and entry["did"].endswith(ends)), "")

    def of(self, page: str, words: str) -> str | None:
        """None when nobody noted such a change: a click in the web app."""
        return next((entry.get("why", "") for entry in self.pages.get(page, [])
                     if words in entry["did"]), None)

    def of_lines(self, page: str, role: str, first: int, last: int,
                 ) -> str | None:
        for entry in self.pages.get(page, []):
            match = _LINES.match(entry["did"])
            if match and match[2] == role and any(
                    a <= last + 1 and first + 1 <= b
                    for a, b in _ranges(match[1])):
                return entry.get("why", "")
        return None

    def of_text(self, page: str, correction: dict) -> str:
        reasons: list[str] = []
        for entry in self.pages.get(page, []):
            match = _LINES.match(entry["did"])
            if not match or not entry.get("why"):
                continue
            whole, words = _WHOLE.match(match[2]), _WORDS.match(match[2])
            if whole and whole[1] == correction["text"]:
                return entry["why"]
            if words and words[2] in correction["text"] and (
                    match[1] == str(correction["line"] + 1)
                    or words[1] in correction["read"]) \
                    and entry["why"] not in reasons:
                reasons.insert(0, entry["why"])
        return " ".join(reasons[-_MOST_REASONS:])


def _ranges(lines: str) -> list[tuple[int, int]]:
    found = []
    for part in lines.split(","):
        first, _, last = part.partition("-")
        if first.isdigit():
            found.append((int(first), int(last) if last.isdigit()
                          else int(first)))
    return found
