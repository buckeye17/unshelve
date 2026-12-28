"""What an agent can do with a book: the tools of the MCP server and the
commands of the command line, defined once.

Each function in TOOLS takes plain values and returns text for a model or a
person to read, or a Picture. Its docstring is what the model is told about
it. Required choices that need care are keyword-only. A page is named by its
position in the scans, from 1, as in the web app, or by its file name.

Everything here is also what the web app does, through the same functions;
only the rules for agents are added: a reason for every change, a journal,
no export while a page is still waiting in Review, and only small corrections
to the text without asking the user.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Literal, NamedTuple

from agent.pictures import NoPicture
from pipeline.edits import EditRefused
from store.book import (BookError, find_page, find_stage, kept_pages,
                        open_book, read_book, set_blank, set_reviewed,
                        set_stage_enabled, set_stage_tool, unprocessed_pages)
from store.issues import (SETTLED, WITH_AGENT, close, correct_line, find_issue,
                          held_back, text_of, unsettled)
from store.issues import raise_issue as put_to_user
from store.journal import entries, record
from store.lock import BookBusy, acquire


class Refused(Exception):
    """The request makes no sense, or is not for an agent to decide. The text
    says what to do instead."""


# Not crashes: the text tells the caller what is wrong
EXPECTED = (Refused, BookError, BookBusy, EditRefused, NoPicture)

_MOST_TEXT_PAGES = 20
_MOST_SHEET_PAGES = 12

# What this process started last, "processing" or "export"
_last_job: str | None = None


class Picture(NamedTuple):
    text: str
    jpeg: bytes


# ── Looking ───────────────────────────────────────────────────────────────────

def status(book: str) -> str:
    """Where a book stands: how far it is processed, which pages wait in
    Review and why, which issues are raised, which steps are on, and whether
    it can be exported. Start here. *book* is the folder that holds the scans, or their jpgs subfolder."""
    notices: list[str] = []
    project = open_book(_folder(book), notices)
    pages = project["pages"]
    missing = {p["filename"] for p in unprocessed_pages(project)}
    out = sum(bool(p.get("left_out")) for p in pages)
    blank = sum(bool(p.get("is_blank")) and not p.get("left_out")
                for p in pages)
    lines = [f"{Path(project['input_dir']).name}: {len(pages)} scans, "
             f"{len(pages) - blank - out - len(missing)} processed, {blank} "
             f"marked blank, {len(missing)} still to process"
             + (f", {out} left out by the user" if out else ""),
             f"Folder: {project['input_dir']}", *notices]
    run = project.get("processed")
    if run:
        lines.append(f"Last complete run: {run['at']}, commit "
                     f"{run.get('commit') or 'unknown'}")
    lines += [_steps_line(project), _text_line(project)]
    busy = _busy(project["input_dir"])
    if busy:
        lines.append(busy)

    waiting = _in_review(project)
    if waiting:
        lines.append(f"\nIn Review ({len(waiting)}):")
        lines += [f"  p.{i}  {page['filename']}  {', '.join(reasons)}"
                  for i, page, reasons in waiting]
    else:
        lines.append("\nIn Review: nothing")
    accepted = sum(bool(p.get("reviewed")) for p in pages)
    if accepted:
        lines.append(f"Accepted after a look: {accepted} page(s)")
    raised = unsettled(project)
    if raised:
        lines.append(f"\nIssues ({len(raised)}):")
        lines += [f"  {_issue_line(project, issue)}" for issue in raised]
    lines.append("Export: " + (_not_ready(project) or "ready"))
    return "\n".join(lines)


def page_info(book: str, page: str) -> str:
    """Everything known about one page: why it is in Review, the printed page
    numbers around it, what each step did with it and which values and tools
    can be changed. *page* is its position in the scans, from 1, or its file
    name."""
    from pipeline.book.review import all_reasons, book_facts, open_reasons
    from pipeline.registry import get_tool, page_tool, tool_names_for_stage
    from store.cache import ImageCache
    project = open_book(_folder(book))
    pages = project["pages"]
    position, entry = _page(project, page)
    facts = book_facts(pages)
    waiting = open_reasons(entry, facts)
    accepted = [r for r in all_reasons(entry, facts) if r not in waiting]
    lines = [f"p.{position} of {len(pages)}, {entry['filename']}"
             + (", marked blank" if entry.get("is_blank") else "")
             + (", left out by the user" if entry.get("left_out") else ""),
             f"In Review: {', '.join(waiting) or 'no'}"]
    if accepted:
        lines.append(f"Accepted after a look: {', '.join(accepted)}")
    around = range(max(0, position - 4), min(len(pages), position + 3))
    lines.append("Printed page numbers: " + ", ".join(
        f"{'>' if i == position - 1 else ''}p.{i + 1} {_number(pages[i])}"
        for i in around))

    cache = ImageCache(Path(project["input_dir"]) / ".unshelve")
    on_disk = cache.load_transforms(entry["filename"]) or {}
    lines.append("Steps, with the values that change_step can set:")
    for cfg in project["stage_configs"]:
        stage = cfg["stage"]
        if stage == "ocr":
            continue
        if not cfg.get("enabled", True):
            lines.append(f"  {stage}: off")
            continue
        done = (entry.get("transforms") or {}).get(stage) or {}
        tool = page_tool(cfg, done)
        specs = get_tool(stage, tool).get("result_schema", [])
        values = done.get("params") or {}
        text = f"  {stage}: {tool}"
        text += "".join(
            f", {s['name']}={_short(values[s['name']])}" + (
                f" ({', '.join(s['components']).lower()})"
                if s["type"] == "box" else "")
            for s in specs if s["name"] in values)
        if done.get("confidence") is not None:
            text += f", confidence {done['confidence']:.2f}"
        if done.get("manual_override") or done.get("tool_override"):
            text += ", set by hand"
        if done.get("failed"):
            text += ", FAILED"
        others = [t for t in tool_names_for_stage(stage) if t != tool]
        if others:
            text += f"  (other tools: {', '.join(others)})"
        lines.append(text)
        lines += [f"    {w.splitlines()[0]}"
                  for w in (on_disk.get(stage) or {}).get("warnings") or []]
    ocr = cache.load_ocr(entry["filename"])
    lines.append("Text: " + (f"{len(ocr['full_text'].split())} words"
                             if ocr else "not read yet; read_text and export do it"))
    if entry["corrections"]:
        lines.append(f"Corrections to the text ({len(entry['corrections'])}):")
        lines += [f"  {_correction(c)}" for c in entry["corrections"]]
    about = [i for i in project["issues"] if i["page"] == entry["filename"]]
    if about:
        lines.append("Issues:")
        lines += [f"  {_issue_line(project, issue)}" for issue in about]
    return "\n".join(lines)


def look(book: str, page: str, view: str = "finished",
         region: list[int] | None = None, size: int = 1400) -> Picture:
    """A picture of one page. *view*: finished; scan (as it came in);
    before_crop (what the crop step gets, with the present crop box in red);
    or a step such as deskew (the page after it). *region* zooms in on left,
    top, right, bottom, in the pixels that the rulers beside the picture
    count. *size* is the longest side of the picture; smaller costs less."""
    from agent.pictures import picture
    if not 200 <= size <= 4000:
        raise Refused("The size must be between 200 and 4000.")
    if region is not None and len(region) != 4:
        raise Refused("A region has four numbers: left, top, right, bottom.")
    project = open_book(_folder(book))
    position, entry = _page(project, page)
    jpeg, shows = picture(project, entry, view, region, size)
    return Picture(f"p.{position}, {entry['filename']}. {shows}", jpeg)


def sheet(book: str, pages: str,
          view: Literal["finished", "scan", "before_crop"] = "finished",
          ) -> Picture:
    """Up to 12 pages in one picture: the cheap way to look over the whole
    book for faults that nothing flagged, such as a missing line, a tilted
    page or a finger. A shaved letter is too small to see here. *pages* is a
    list of positions such as 1-12 or 3,8,20. *view* as for look."""
    from agent.pictures import sheet as draw
    project = open_book(_folder(book))
    chosen = _pages(project, pages, _MOST_SHEET_PAGES)
    return Picture(f"{view}: " + ", ".join(f"p.{i}" for i, _ in chosen),
                   draw(project, [
                       (i, p, "blank" if p.get("is_blank") else _number(p))
                       for i, p in chosen], view))


def read_text(book: str, pages: str, lines: bool = False) -> str:
    """The recognised text of up to 20 pages with the corrections made to it,
    reading those that have none yet. *pages* is a list of positions such as
    12 or 12-15. With *lines* the text comes as it is printed: every line with
    its number and its place on the page (left, top, right, bottom, which look
    takes as region), as correct_text needs it. The ocr step must be on."""
    from exporters.ocr_text import page_texts
    from pipeline.runner import recognise_text
    from store.cache import ImageCache
    from store.lock import book_lock
    project = open_book(_folder(book))
    chosen = _pages(project, pages, _MOST_TEXT_PAGES)
    if not find_stage(project, "ocr").get("enabled", True):
        raise Refused("Text recognition is off for this book. Turn the step "
                      "ocr on first.")
    folder, cache = project["input_dir"], ImageCache(
        Path(project["input_dir"]) / ".unshelve")
    wanted = {**project, "pages": [p for _, p in chosen]}
    error = None
    if any(ocr is None for _, ocr in page_texts(wanted, cache)):
        with book_lock(folder, "reading text"):
            error = recognise_text(folder, wanted["pages"],
                                   project["stage_configs"])
        project = read_book(folder)     # some corrections may not fit now
        chosen = [(i, project["pages"][i - 1]) for i, _ in chosen]
        wanted = {**project, "pages": [p for _, p in chosen]}
    texts = {p["filename"]: ocr for p, ocr in page_texts(wanted, cache)}
    parts = [error] if error else []
    for position, page in chosen:
        ocr = texts.get(page["filename"])
        body = "[marked blank]" if page.get("is_blank") else \
            "[no text: the page has not been processed]" if ocr is None else \
            _numbered(project, page["filename"]) if lines else \
            ocr["full_text"].strip() or "[no words found]"
        parts.append(f"── p.{position} ({_number(page)}) ──\n{body}")
    return "\n\n".join(parts)


# ── Processing and exporting ──────────────────────────────────────────────────

def process(book: str, *, every_page: bool = False) -> str:
    """Process the pages that have no result yet, then check the whole book:
    even margins, blank pages, page numbers, and the text when the ocr step is
    on. *every_page* does all pages again, which is needed after changing a
    step for the whole book; what was set by hand on single pages stays."""
    global _last_job
    import runtime
    if _exporting():
        raise Refused("An export is still running.")
    folder = _folder(book)
    first = open_book(folder)       # says what is wrong with the folder
    count = len(first["pages"] if every_page else unprocessed_pages(first))
    runtime.submit_pipeline(folder, only_new=not every_page)
    _last_job = "processing"
    record(folder, "Processed every page" if every_page else
                   f"Processed the {count} page(s) without a result")
    return f"Started: {count} page(s) to process, then the checks of the book."


def export(book: str, format: Literal["pdf", "epub", "text"], *,
           settings: dict | None = None, overwrite: bool = False) -> str:
    """Write the finished book to its folder. Refused while a page is waiting
    in Review or an issue is not settled. *settings* are optional. pdf: output_path, page_size,
    colour_mode, jpeg_quality, include_ocr_layer. epub: output_path, title,
    author, language, isbn, embed_images. text: output_dir. *overwrite*
    replaces an earlier file; without it an existing one is left alone."""
    global _last_job
    import runtime
    from exporters.run import export_book, with_defaults
    project = open_book(_folder(book))
    problem = _not_ready(project)
    if problem:
        raise Refused(f"Not exported: {problem}")
    if runtime.running_book() or _exporting():
        raise Refused("Something is still running. Wait for it to finish.")
    folder = Path(project["input_dir"])
    known = with_defaults(folder, format, None)
    unknown = set(settings or {}) - set(known)
    if unknown:
        raise Refused(f"Unknown settings: {', '.join(sorted(unknown))}. "
                      f"For {format} there are: {', '.join(known)}.")
    chosen = with_defaults(folder, format, settings)
    target = Path(chosen["output_path"]) if "output_path" in chosen else \
        Path(chosen["output_dir"]) / f"{folder.name}.txt"
    if target.exists() and not overwrite:
        raise Refused(f"{target} exists already. Ask for it to be overwritten "
                      f"only if it is an earlier export of this book that is "
                      f"no longer needed, or give another path.")

    def write():
        result = export_book(folder, format, settings,
                             runtime.report_export_progress)
        if result.path:
            record(folder, f"Exported {result.path}")
        return result
    runtime.submit_export(write)
    _last_job = "export"
    return f"Started: writing {target}"


def job() -> tuple[bool, str]:
    """Whether this process is processing or exporting a book, and how far it
    is or how it ended."""
    import runtime
    if _exporting():
        return True, runtime.poll_export().get("progress") or "Exporting"
    running = runtime.running_book()
    state, *_, margins = runtime.poll_pipeline(seen=1 << 60)
    if running or state["running"]:
        return True, _progress(state)
    if _last_job is None:
        return False, "Nothing is running."
    if _last_job == "export":
        ended = runtime.poll_export()
        if ended.get("error"):
            return False, f"The export failed: {ended['error']}"
        path, warning = ended.get("output_path"), ended.get("warning")
        return False, " ".join(filter(None, (
            f"Exported to {path}." if path else "Nothing was exported.",
            warning)))
    lines = [("Stopped" if state["cancelled"] else "Finished")
             + f" after {state['done']} of {state['total']} page(s)."]
    if state["errors"]:
        lines += [f"{len(state['errors'])} problem(s):", *state["errors"]]
    if state["text_error"]:
        lines.append(state["text_error"])
    moved = (margins or {}).get("pages") or []
    if moved and state["total"] < _in_book():    # not on a run of every page
        lines.append("New margins, to match the rest of the book, on "
                     + ", ".join(f"p.{i + 1}" for i in moved))
    return False, "\n".join(lines)


def progress(seconds: int = 0) -> str:
    """How far the processing or export is that was started here. Waits up to
    *seconds* (at most 50) for it to finish."""
    end = time.monotonic() + min(seconds, 50)
    while True:
        running, text = job()
        if not running or time.monotonic() >= end:
            return ("Still running. " if running else "") + text
        time.sleep(0.3)


def stop() -> str:
    """Stop the processing that was started here. Pages that are finished keep
    their result, and processing the book again goes on from there."""
    import runtime
    if not runtime.running_book():
        raise Refused("Nothing is being processed.")
    runtime.cancel_pipeline()
    return "Stopping, once the pages being worked on are finished."


# ── Changing ──────────────────────────────────────────────────────────────────

def change_step(book: str, page: str, step: str, *, why: str,
                values: dict | None = None, tool: str | None = None,
                automatic: bool = False) -> str:
    """Change what one step does on one page, and process the page again from
    there. Give one of: *values* to set by hand, by the names page_info lists
    (crop_box is left, top, right, bottom in pixels of the before_crop view;
    pad_px of the margin step is the white added on each side, in the same
    order and pixels);
    *tool* to use another tool on this page; or *automatic* to undo either.
    Look at the page afterwards. *why* goes into the journal."""
    from pipeline import edits
    if sum((values is not None, tool is not None, automatic)) != 1:
        raise Refused("Give exactly one of: values, tool, automatic.")
    _need_reason(why)
    project = open_book(_folder(book))
    folder = project["input_dir"]
    position, entry = _page(project, page)
    cfg = find_stage(project, step)
    if values is not None:
        _check_values(project, entry, cfg, values)
        edited = edits.set_values(folder, entry["filename"], step, values)
        did = ", ".join(f"{k} to {_short(v)}" for k, v in values.items())
        did = f"set {did}"
    elif tool is not None:
        _check_tool(step, tool)
        edited = edits.change_tool(folder, entry["filename"], step, tool)
        did = f"used {tool}"
    else:
        edited = edits.reset_stage(folder, entry["filename"], step)
        did = "back to automatic"
    record(folder, f"p.{position}, {step}: {did}", why,
                   [entry["filename"]])
    return _after_edit(edited, position, entry["filename"], step)


def reset_page(book: str, page: str, *, why: str) -> str:
    """Drop everything set by hand on one page and process it again with the
    book's settings. *why* goes into the journal."""
    from pipeline import edits
    _need_reason(why)
    project = open_book(_folder(book))
    position, entry = _page(project, page)
    edited = edits.reset_page(project["input_dir"], entry["filename"])
    record(project["input_dir"], f"p.{position}: reset", why,
                   [entry["filename"]])
    return _after_edit(edited, position, entry["filename"])


def mark_blank(book: str, pages: str, *, why: str, undo: bool = False) -> str:
    """Mark pages as blank, so that they come out empty, or with *undo* as
    not blank. Look at the scan first: faint text that shows through from the
    other side is no print, but a single small line is. *pages* is a list of
    positions such as 4 or 2,6. *why* goes into the journal."""
    _need_reason(why)
    project = open_book(_folder(book))
    chosen = _pages(project, pages)
    names = [p["filename"] for _, p in chosen]
    set_blank(project["input_dir"], names, not undo)
    listed = ", ".join(f"p.{i}" for i, _ in chosen)
    did = f"{listed}: marked as {'not blank' if undo else 'blank'}"
    record(project["input_dir"], did, why, names)
    after = read_book(project["input_dir"])
    if undo and any(p["filename"] in names for p in unprocessed_pages(after)):
        did += ". Process the book again, as this has no result yet."
    waiting = [f"p.{i} ({', '.join(reasons)})" for i, page, reasons
               in _in_review(after) if page["filename"] in names]
    return did + (f"\nStill in Review: {'; '.join(waiting)}" if waiting else "")


def accept(book: str, page: str, *, why: str, undo: bool = False) -> str:
    """Take a page out of Review after looking at it, because it is fine as it
    is; *undo* puts it back. Never do this to get an export through: raise an
    issue about a page you are unsure of. A page that was scanned
    twice, or that breaks the order because a scan is missing, is always for
    the user. *why* goes into the journal."""
    from pipeline.book.review import all_reasons, book_facts, open_reasons
    _need_reason(why)
    project = open_book(_folder(book))
    position, entry = _page(project, page)
    facts = book_facts(project["pages"])
    waiting = open_reasons(entry, facts)
    if undo:
        set_reviewed(project["input_dir"], entry["filename"], [])
        did = "back in Review"
    else:
        if not waiting:
            raise Refused(f"p.{position} is not in Review."
                          if not _in_review(project, entry) else
                          f"p.{position} has only issues, which the user "
                          f"settles in the web app.")
        for reason in waiting:
            if reason.startswith("duplicate scan"):
                raise Refused(f"p.{position}: {reason}. Which copy stays is "
                              f"for the user to decide. Compare the two, and "
                              f"say with raise_issue which is better.")
            if reason == "not processed":
                raise Refused(f"p.{position} has no result. Process the book, "
                              f"or find out why the scan can't be read.")
        set_reviewed(project["input_dir"], entry["filename"],
                     all_reasons(entry, facts))
        did = f"accepted ({', '.join(waiting)})"
    record(project["input_dir"], f"p.{position}: {did}", why,
                   [entry["filename"]])
    return f"p.{position}: {did}"


def correct_text(book: str, page: str, wrong: str, right: str, *, why: str,
                 line: int | None = None, ask: bool = False) -> str:
    """Correct the recognised text of a page where it differs from the print.
    Look at the print first: this is for what the recognition misread, never
    for the author's own spelling or errors. *wrong* is part of one printed
    line as read_text gives it with lines, and *right* takes its place (empty:
    it is no print). When *wrong* is there more than once, give the number of
    the *line*. A change of a letter or two in a word, or of the spaces, is
    made at once. A larger one, or with *ask* any that you are unsure of, is
    put to the user as an issue with your correction as the recommendation.
    Putting the misread text back takes your correction back. *why* says what
    the print shows; the user reads it."""
    from pipeline.book.corrections import is_small_fix
    _need_reason(why)
    project = open_book(_folder(book))
    folder = project["input_dir"]
    position, entry = _page(project, page)
    text = _text(project, position, entry)
    if not wrong.strip():
        raise Refused("Give the words that are wrong, with a word beside them "
                      "if one is missing.")
    at = _find(text.lines, wrong, line)
    before = text.lines[at]
    after = " ".join(before.replace(wrong, right, 1).split())
    if after == before:
        raise Refused("That changes nothing.")
    settled = text.used.get(at)
    if settled and settled["by_user"]:
        raise Refused(f"The user has settled line {at + 1}. It says: "
                      f"{settled['text']}")
    if ask or not is_small_fix(text.raw[at], after):
        issue = _raise(project, entry, "text", why, "", line=at,
                       read=text.raw[at], text=after)
        return (f"Put to the user as issue #{issue['id']}, with your "
                f"correction as the recommendation: line {at + 1} of "
                f"p.{position}, {after or '(no text)'}")
    correct_line(folder, entry["filename"], at, after)
    did = f"p.{position}, line {at + 1}: \u201c{wrong}\u201d corrected to " \
          f"\u201c{right}\u201d"
    record(folder, did, why, [entry["filename"]])
    return f"{did}\nThe line now says: {after or '(no text)'}"


# ── Asking the user ───────────────────────────────────────────────────────────

def raise_issue(book: str, page: str,
                kind: Literal["text", "page", "missing scan",
                              "duplicate scan"], *,
                saw: str, recommends: str, line: int | None = None,
                again: bool = False) -> str:
    """Put a problem to the user that you can't settle, or that is for the
    user to decide: always a missing or duplicate scan. They answer in the web
    app, and until then the book is not exported. *kind* page: something is
    wrong with how the page looks. missing scan: *page* is the last one before
    the gap. text: you can't tell what a printed *line* says (its number in
    read_text with lines); where you can, use correct_text instead. *saw* is
    what is wrong and how you know, *recommends* what you would do about it,
    both in plain words for somebody who has not followed your work. *again*
    is needed where the user has settled the same before: only when something
    new speaks for it."""
    if not saw.strip() or not recommends.strip():
        raise Refused("Say what you saw and what you recommend: the user "
                      "decides by it.")
    project = open_book(_folder(book))
    position, entry = _page(project, page)
    details = {}
    if kind == "text":
        text = _text(project, position, entry)
        if line is None or not 1 <= line <= len(text.lines):
            raise Refused(f"Give the number of the line, from 1 to "
                          f"{len(text.lines)}.")
        details = {"line": line - 1, "read": text.raw[line - 1]}
        settled = text.used.get(line - 1)
        if settled and settled["by_user"] and not again:
            raise Refused(f"The user has settled this line. It says: "
                          f"{settled['text']}")
    elif line is not None:
        raise Refused("Only an issue about the text has a line.")
    else:
        earlier = [i for i in project["issues"] if i["kind"] == kind
                   and i["page"] == entry["filename"]
                   and i["state"] == SETTLED]
        if earlier and not again:
            raise Refused("The user has settled this before:\n"
                          + _issue_line(project, earlier[-1]))
    issue = _raise(project, entry, kind, saw, recommends, **details)
    return f"Raised as issue #{issue['id']} on p.{position}."


def issues(book: str) -> str:
    """Every issue raised about this book, with the user's answers. Those left
    to you are yours to do; say with close_issue when they are done."""
    project = open_book(_folder(book))
    todo = {i["id"] for i in unsettled(project)}
    return "\n".join(
        [_issue_line(project, i) for i in unsettled(project)]
        + [_issue_line(project, i) for i in project["issues"]
           if i["id"] not in todo]) or "None."


def close_issue(book: str, issue: int, *, why: str) -> str:
    """Close an issue without the user: because you have done what they left
    to you, or because it was a mistake to raise it. *why* says which, and
    what you did."""
    _need_reason(why)
    folder = open_book(_folder(book))["input_dir"]
    mine = find_issue(read_book(folder), issue)["state"] == WITH_AGENT
    closed = close(folder, issue, f"{'Done' if mine else 'Taken back'} by the "
                                  f"agent: {why.strip()}")
    record(folder, f"Issue #{issue} closed", why, [closed["page"]])
    return f"Issue #{issue} is closed."


def set_step(book: str, step: str, *, why: str,
             enabled: bool | None = None, tool: str | None = None) -> str:
    """Turn a step on or off for the whole book, or choose its tool. Turning
    ocr on is needed for text, EPUB and a PDF that can be searched. For any
    other step, process every page afterwards. *why* goes into the journal."""
    _need_reason(why)
    if enabled is None and tool is None:
        raise Refused("Say whether to turn the step on or off, or which tool "
                      "to use.")
    project = open_book(_folder(book))
    find_stage(project, step)
    did = []
    if tool is not None:
        _check_tool(step, tool)
        set_stage_tool(project["input_dir"], step, tool)
        did.append(f"tool {tool}")
    if enabled is not None:
        set_stage_enabled(project["input_dir"], step, enabled)
        did.append("on" if enabled else "off")
    record(project["input_dir"],
                   f"Whole book, {step}: {', '.join(did)}", why)
    after = "Process the book to read the text." if step == "ocr" else \
        "Process every page for this to take effect."
    return f"{step}: {', '.join(did)}. {after}"


# ── History ───────────────────────────────────────────────────────────────────

def journal(book: str) -> str:
    """What agents and the command line did to this book so far, and why."""
    found = entries(_folder(book))
    return "\n".join(
        f"{e['at'][:16].replace('T', ' ')}  {e['did']}"
        + (f"  Why: {e['why']}" if e.get("why") else "") + f"  [{e['by']}]"
        for e in found) or "Nothing yet."


def changes(book: str) -> str:
    """The commits to unshelve since this book was processed, and the files
    they touch, to tell what processing it again would improve."""
    from version import commits_since, current_commit
    project = open_book(_folder(book))
    counts: dict[str, int] = {}
    for page in project["pages"]:
        if page.get("commit"):
            counts[page["commit"]] = counts.get(page["commit"], 0) + 1
    run = project.get("processed") or {}
    used = list(counts) or [c for c in [run.get("commit")] if c]
    if not used:
        raise Refused("It is not known which version processed this book: it "
                      "has not been processed, or that was before unshelve "
                      "recorded its version.")
    lines = [f"Processed {run['at']}" if run.get("at") else
             "Never processed completely"]
    lines += [f"  {n} page(s) by commit {c}" for c, n in counts.items()]
    lines.append(f"Now: commit {current_commit()}")
    # Pages of different age: from the oldest on
    logs = {c: commits_since(c) for c in used}
    if None in logs.values():
        gone = ", ".join(c for c, log in logs.items() if log is None)
        raise Refused(f"Not in this repository's history: {gone}.")
    longest = max(logs.values(), key=len)
    if any(c.endswith("-dirty") for c in used):
        lines.append("Some of it was processed by code with uncommitted "
                     "changes, which the commits below may include.")
    lines.append(f"\n{len(longest)} commit(s) since:")
    return "\n".join(lines + longest)


def guide() -> str:
    """How to take a book from scans to finished files, and what to leave to
    the user. Read this before working on a book."""
    return (Path(__file__).parent / "guide.md").read_text("utf-8")


# In the order they are listed
TOOLS = (guide, status, process, page_info, look, sheet, read_text,
         change_step, reset_page, mark_blank, accept, correct_text,
         raise_issue, issues, close_issue, set_step, export, journal, changes)
# These follow a job of the process they run in, which the command line
# itself does until the job ends
JOB_TOOLS = (progress, stop)
READ_ONLY = {guide, status, page_info, look, sheet, issues, journal, changes,
             progress}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _folder(book: str) -> str:
    folder = Path(str(book).strip().strip("\"'")).expanduser().resolve()
    # The scans' own subfolder means the book around it
    return str(folder.parent if folder.name.lower() == "jpgs" else folder)


def _need_reason(why: str) -> None:
    if not why.strip():
        raise Refused("Say why: the user reads it in the journal.")


def _page(project: dict, page: str) -> tuple[int, dict]:
    """(position from 1, page)"""
    pages, text = project["pages"], str(page).strip().removeprefix("p.")
    if text.isdigit():
        if not 1 <= int(text) <= len(pages):
            raise Refused(f"There is no p.{text}: the book has {len(pages)} "
                          f"scans, counted from 1.")
        return int(text), pages[int(text) - 1]
    entry = find_page(project, text)
    return pages.index(entry) + 1, entry


def _pages(project: dict, pages: str, most: int | None = None,
           ) -> list[tuple[int, dict]]:
    chosen: dict[int, dict] = {}
    for part in str(pages).split(","):
        first, dash, last = part.strip().partition("-")
        if dash and first.strip().isdigit() and last.strip().isdigit():
            # The end may be past the last page: "37-48" of 40
            last = str(min(int(last), len(project["pages"])))
            for position in range(int(first), int(last) + 1):
                chosen.update([_page(project, str(position))])
        else:
            chosen.update([_page(project, part)])
    if not chosen:
        raise Refused(f"No pages in {pages!r}.")
    if most and len(chosen) > most:
        raise Refused(f"That is {len(chosen)} pages; at most {most} at a time.")
    return sorted(chosen.items())


def _in_review(project: dict, only: dict | None = None,
               ) -> list[tuple[int, dict, list[str]]]:
    """The pages waiting in Review, or whether the page *only* is there."""
    from pipeline.book.review import book_facts, review_reasons
    facts = book_facts(project["pages"], project.get("issues"))
    return [(i, page, reasons) for i, page in enumerate(project["pages"], 1)
            if only in (None, page)
            and (reasons := review_reasons(page, facts))]


def _text(project: dict, position: int, page: dict):
    """The page's printed lines (corrections.PageText)."""
    if page.get("is_blank"):
        raise Refused(f"p.{position} is marked as blank.")
    text = text_of(project, page["filename"])
    if text is None:
        raise Refused(f"There are no printed lines for p.{position}. Read its "
                      f"text with read_text first; the text recognition tool "
                      f"docling_tool gives none.")
    return text


def _numbered(project: dict, filename: str) -> str:
    text = text_of(project, filename)
    if text is None:
        raise Refused("This text recognition tool does not say where the "
                      "lines are. Leave out lines.")
    return "\n".join(f"{i} {[int(v) for v in box]} {line}"
                     for i, (line, box) in enumerate(
                         zip(text.lines, text.boxes), 1)) or "[no words found]"


def _find(lines: list[str], wrong: str, line: int | None) -> int:
    """The one printed line with *wrong* in it, from 0."""
    if line is not None and not 1 <= line <= len(lines):
        raise Refused(f"The page has lines 1 to {len(lines)}.")
    found = [i for i, text in enumerate(lines) if wrong in text
             and line in (None, i + 1)]
    if not found:
        raise Refused(f"\u201c{wrong}\u201d is not in "
                      + (f"line {line}." if line else "any printed line of the "
                         "page. Take it from read_text with lines: the text "
                         "must be within one line, as it is printed."))
    if len(found) > 1:
        listed = ", ".join(str(i + 1) for i in found)
        raise Refused(f"\u201c{wrong}\u201d is in the lines {listed}. Give the "
                      f"line, or more of its words.")
    if lines[found[0]].count(wrong) > 1:
        raise Refused(f"\u201c{wrong}\u201d is in line {found[0] + 1} more than "
                      f"once. Give more of the words around it.")
    return found[0]


def _raise(project: dict, page: dict, kind: str, saw: str, recommends: str,
           **details) -> dict:
    """Raise it unless that is done already, and note it in the journal."""
    same = next((i for i in unsettled(project)
                 if (i["page"], i["kind"], i["line"], i["read"]) == (
                     page["filename"], kind, details.get("line"),
                     details.get("read"))), None)
    if same:
        raise Refused(f"This is raised already:\n{_issue_line(project, same)}")
    folder = project["input_dir"]
    issue = put_to_user(folder, page["filename"], kind, saw.strip(),
                        recommends.strip(), **details)
    record(folder, f"p.{project['pages'].index(page) + 1}: raised issue "
                   f"#{issue['id']} ({kind})", saw, [page["filename"]])
    return issue


def _issue_line(project: dict, issue: dict) -> str:
    position = 1 + next(i for i, p in enumerate(project["pages"])
                        if p["filename"] == issue["page"])
    text = f"#{issue['id']}  p.{position}, {issue['kind']}: {issue['saw']}"
    if issue["read"] is not None:
        text += f"  Read as: {issue['read']}"
    if issue["text"] is not None:
        text += f"  Recommended: {issue['text'] or '(no text)'}"
    if issue["recommends"]:
        text += f"  Recommended: {issue['recommends']}"
    text += {SETTLED: f"  SETTLED. {issue['answer']}",
             WITH_AGENT: "  LEFT TO YOU by the user"}.get(
                 issue["state"], "  Waits for the user")
    return text + (f". The user's note: {issue['note']}" if issue["note"]
                   else "")


def _correction(correction: dict) -> str:
    if correction["read"] == correction["text"]:
        return f"right as it was read: {correction['text']}  [by the user]"
    return (f"{correction['read']}  ->  {correction['text'] or '(no text)'}  "
            f"[{'the user' if correction['by_user'] else correction['by']}]")


def _not_ready(project: dict) -> str | None:
    """Why the book can't be exported yet."""
    missing = len(unprocessed_pages(project))
    if missing:
        return f"{missing} page(s) are still to be processed."
    from pipeline.book.review import book_facts, open_reasons
    facts = book_facts(project["pages"])
    waiting = [(i, page, None) for i, page in enumerate(project["pages"], 1)
               if open_reasons(page, facts)]
    if waiting:
        listed = ", ".join(f"p.{i}" for i, _, _ in waiting[:10])
        more = f" and {len(waiting) - 10} more" if len(waiting) > 10 else ""
        return (f"{len(waiting)} page(s) are waiting in Review: {listed}{more}. "
                f"Fix or accept those you are sure about, and raise an issue "
                f"where you are not; the user settles those in the web app.")
    return held_back(project)


def _steps_line(project: dict) -> str:
    on, off = [], []
    for cfg in project["stage_configs"]:
        if cfg.get("enabled", True):
            on.append(f"{cfg['stage']} ({cfg['tool_name']})")
        else:
            off.append(cfg["stage"])
    return f"Steps on: {', '.join(on)}" + (f"; off: {', '.join(off)}" if off else "")


def _text_line(project: dict) -> str:
    from store.cache import ImageCache
    if not find_stage(project, "ocr").get("enabled", True):
        return "Text: not read, because the step ocr is off"
    cache = ImageCache(Path(project["input_dir"]) / ".unshelve")
    wanted = [p for p in kept_pages(project) if not p.get("is_blank")]
    read = sum(cache.ocr_path(p["filename"]).exists() for p in wanted)
    return f"Text: read on {read} of {len(wanted)} pages"


def _busy(folder: str) -> str | None:
    """Who is changing the book just now, if anyone."""
    running, text = job()
    if running:
        return f"Running here: {text}"
    try:
        acquire(folder, "looking at the book", wait=0).release()
    except BookBusy as exc:
        return str(exc)
    return None


def _in_book() -> int:
    """How many pages the book of the last run has, without its blanks."""
    import runtime
    layout = runtime.run_layout()
    return len(layout["positions"]) - len(layout["blank"])


def _exporting() -> bool:
    import runtime
    return runtime.poll_export().get("done") is False


def _progress(state: dict) -> str:
    phases = {
        "pages": ("Processing pages", "done", "total"),
        "margins": ("Making margins even", "margin_done", "margin_total"),
        "blanks": ("Looking for blank pages", "blank_done", "blank_total"),
        "verifying": ("Reading page numbers", "verify_done", "verify_total"),
        "text": ("Reading text", "text_done", "text_total"),
    }
    label, done, total = phases[state["phase"]]
    text = f"{label}: {state[done]} of {state[total]}" if state[total] \
        else label
    if state["seconds_left"] is not None:
        left = round(state["seconds_left"] / 60)
        text += f", {f'about {left} min' if left else 'under a minute'} left " \
                f"in this step"
    return text + (", stopping" if state["cancelling"] else "")


def _number(page: dict) -> str:
    from pipeline.book.page_numbers import int_to_roman
    from pipeline.book.review import is_cover
    if is_cover(page):
        return "cover"
    entry = page.get("page_number") or {}
    if entry.get("number") is None:
        return "no number"
    number = int_to_roman(entry["number"]) if entry.get("kind") == "roman" \
        else str(entry["number"])
    return f"#{number} {entry.get('status')}"


def _short(value) -> str:
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_short, value)) + "]"
    return str(value)


def _check_tool(step: str, tool: str) -> None:
    from pipeline.registry import tool_names_for_stage
    names = tool_names_for_stage(step)
    if tool not in names:
        raise Refused(f"The step {step} has no tool {tool}. There are: "
                      f"{', '.join(names)}.")


def _check_values(project: dict, page: dict, cfg: dict, values: dict) -> None:
    """The web app's controls allow only sensible values; an agent can write
    anything."""
    from pipeline.registry import get_tool, page_tool
    entry = (page.get("transforms") or {}).get(cfg["stage"]) or {}
    tool = page_tool(cfg, entry)
    specs = {s["name"]: s for s in
             get_tool(cfg["stage"], tool).get("result_schema", [])}
    if not values or set(values) - set(specs):
        raise Refused(f"The values of {cfg['stage']} ({tool}) are: "
                      f"{', '.join(specs) or 'none that can be set'}.")
    for name, value in values.items():
        spec = specs[name]
        if spec["type"] == "box":
            parts = ", ".join(spec["components"]).lower()
            if not isinstance(value, (list, tuple)) \
                    or len(value) != len(spec["components"]) \
                    or not all(_is_number(v) for v in value):
                raise Refused(f"{name} takes {len(spec['components'])} "
                              f"numbers: {parts}.")
            if name.endswith("_box") and not (
                    0 <= value[0] < value[2] and 0 <= value[1] < value[3]):
                raise Refused(f"{name} is {parts} in pixels, with left before "
                              f"right and top before bottom.")
            continue
        low, high = spec.get("min"), spec.get("max")
        if not _is_number(value) or (low is not None and value < low) \
                or (high is not None and value > high):
            limits = f" from {low} to {high}" if high is not None else \
                f" of at least {low}" if low is not None else ""
            raise Refused(f"{name} is a number{limits}.")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _after_edit(project: dict, position: int, filename: str,
                step: str | None = None) -> str:
    from pipeline.book.review import book_facts, review_reasons
    page = find_page(project, filename)
    reasons = review_reasons(page, book_facts(project["pages"],
                                              project["issues"]))
    done = page.get("transforms") or {}
    failed = [s for s, e in done.items() if (e or {}).get("failed")]
    text = f"p.{position} was processed again."
    if step and done.get(step):
        shown = {k: v for k, v in done[step]["params"].items()
                 if k.endswith("_box") or not isinstance(v, (dict, list))}
        text += f" {step}: {done[step]['tool']}" + "".join(
            f", {k}={_short(v)}" for k, v in shown.items())
    if failed:
        text += f" FAILED: {', '.join(failed)}."
    return text + f"\nIn Review: {', '.join(reasons) or 'no'}. " \
                  f"Look at the page to see whether it came out right."
