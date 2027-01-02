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

from agent import preferences
from agent.pictures import NoPicture
from pipeline import recipe
from pipeline.edits import EditRefused
from store.book import (BookError, add_fault, find_page, find_stage,
                        kept_pages, open_book, read_book, set_blank,
                        set_line_roles, set_reviewed, set_setup, set_stage,
                        standard_stage, unprocessed_pages)
from store.book import set_details as store_details
from store.book import set_outline as store_outline
from store.book import set_pictures as store_pictures
from store.issues import (SETTLED, WITH_AGENT, close, correct_line, find_issue,
                          held_back, text_of, unsettled)
from store.issues import raise_issue as put_to_user
from store.journal import entries, record
from store.lock import BookBusy, acquire, user_at_work


class Refused(Exception):
    """The request makes no sense, or is not for an agent to decide. The text
    says what to do instead."""


# Not crashes: the text tells the caller what is wrong
EXPECTED = (Refused, BookError, BookBusy, EditRefused, NoPicture,
            recipe.NotForBooks)

_MOST_TEXT_PAGES = 20
_MOST_SHEET_PAGES = 12
_MOST_TRIED_PAGES = 12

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
    setup = project["setup"]
    lines.append(f"Set up by {setup['by']} on {len(setup['pages'])} sample "
                 f"page(s): {setup['why']}" if setup else
                 "Not set up: nobody has tried the steps on sample pages")
    lines += [f"Fault of the step {_fault_line(project, fault)}"
              for fault in project["faults"]]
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
    author, language, isbn (better set for good with set_details),
    embed_images (Pictures: those that structure names; None; or All pages as
    fallback: an image of every page before its text). text: output_dir. *overwrite*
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
    # What the user has set for all files of this kind, unless told otherwise
    settings = {**preferences.files(format), **(settings or {})}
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
    made at once, and so is the number of a footnote that is on the page. A
    larger one, or with *ask* any that you are unsure of, is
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
    _refuse_doubling(before, wrong, right)
    after = " ".join(before.replace(wrong, right, 1).split())
    if after == before:
        raise Refused("That changes nothing.")
    settled = text.used.get(at)
    if settled and settled["by_user"]:
        raise Refused(f"The user has settled line {at + 1}. It says: "
                      f"{settled['text']}")
    if ask or not (is_small_fix(text.raw[at], after)
                   or _is_note_number(project, position, at, text.raw[at],
                                      after)):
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


# ── The structure of the EPUB ─────────────────────────────────────────────────

def structure(book: str, pages: str | None = None) -> str:
    """How the book goes into the EPUB: its title and author, its chapters in
    the form that set_outline takes, the footnotes that no mark in the text
    was found for, and the pages with pictures. With *pages* (up to 20
    positions such as 12 or 12-15) instead what each printed line of them is:
    text, heading, quote, note (a footnote), header (a running header or page
    number, left out), picture (lettering inside a picture) or skip, with the
    number and the place of the line, and where the pictures are."""
    from pipeline.book.layout import book_layout
    from pipeline.book.outline import book_outline
    from store.cache import ImageCache
    project = open_book(_folder(book))
    cache = ImageCache(Path(project["input_dir"]) / ".unshelve")
    chosen = pages and _pages(project, pages, _MOST_TEXT_PAGES)
    wanted = [p for p in kept_pages(project) if not p.get("is_blank")]
    unread = sum(not cache.ocr_path(p["filename"]).exists() for p in wanted)
    if unread == len(wanted):
        raise Refused("The text of this book has not been read. Turn the step "
                      "ocr on and process it.")
    layout = book_layout(project, cache)
    outline = book_outline(project, layout)
    note = [f"The text of {unread} page(s) has not been read yet, so this is "
            f"not final. Process the book first."] if unread else []
    if chosen:
        return "\n\n".join(note + [_page_structure(layout, i, page)
                                   for i, page in chosen])
    return "\n".join(note + _book_structure(project, layout, outline))


def _book_structure(project: dict, layout, outline) -> list[str]:
    from exporters.run import _details
    details = _details(Path(project["input_dir"]))
    lines = [", ".join(f"{name}: {value or '(not set)'}"
                       for name, value in details.items())]
    source = {"set": "set by hand", "contents": "from the contents page",
              "pages": "from the look of the pages, as no contents page was "
                       "found", "none": "none found"}[outline.source]
    lines.append(f"\nChapters, {source}:")
    for chapter in outline.chapters:
        sheet = layout.sheets[chapter.sheet]
        lines.append(f"  {'>' * (chapter.level - 1)}{sheet.position}: "
                     f"{chapter.title}" + (
                         "" if chapter.sure else "    (this title was not "
                         "found on the page)"))
    if outline.lost:
        lines.append("Named by the contents page, but not found in the book: "
                     + "; ".join(outline.lost))
    loose = [note for note in layout.notes if not note.ref]
    lines.append(f"\nFootnotes: {len(layout.notes)}, "
                 f"{len(layout.notes) - len(loose)} linked to their marks in "
                 f"the text")
    if loose:
        lines.append("Without a mark in the text:")
        for note in loose:
            told = " (told from the notes around it)" if note.guessed else ""
            lines.append(f"  p.{layout.sheets[note.sheet].position}, note "
                         f"{note.mark or '?'}{told}: "
                         f"{_shortened(note.parts[0][1][0].text)}")
    pictures = [sheet for sheet in layout.sheets if sheet.pictures]
    lines.append("\nPages with pictures: " + (", ".join(
        f"p.{sheet.position}" + (f" ({len(sheet.pictures)})"
                                 if len(sheet.pictures) > 1 else "")
        for sheet in pictures) or "none"))
    lost = [(sheet, what) for sheet in layout.sheets for what in sheet.lost]
    if lost:
        lines.append("\nSet by hand, but fitting the page no longer. Set them "
                     "again:")
        lines += [f"  p.{sheet.position}: {what}" for sheet, what in lost]
    return lines


def _page_structure(layout, position: int, page: dict) -> str:
    from pipeline.book.blocks import quoted_lines
    sheet = next((s for s in layout.sheets if s.position == position), None)
    head = f"── p.{position} ({_number(page)}) ──"
    if sheet is None:
        return f"{head}\nnot in the book (blank, or left out)"
    if sheet.cover:
        return f"{head}\na cover, which goes in as a picture"
    lines = [head]
    if not sheet.lines:
        lines.append("no printed lines: " + (
            "its text has not been read" if sheet.ocr is None else
            "no words found, or the text recognition tool does not say where "
            "they are"))
    # Quotations are known by their small type, which the role doesn't say
    quoted = quoted_lines(layout, sheet)
    lines += [f"{line.n + 1} {[int(v) for v in line.box]} "
              f"{'quote' if line.n in quoted else line.role}"
              f"{' (set by hand)' if line.by_hand else ''}: {line.text}"
              for line in sorted(sheet.lines, key=lambda line: line.n)]
    by_hand = " (set by hand)" if page.get("pictures") is not None else ""
    lines.append(f"Pictures{by_hand}: " + (", ".join(
        str([int(v) for v in box]) for box in sheet.pictures) or "none"))
    if sheet.rows:
        lines.append("In the book as text, though not among the lines: "
                     + ", ".join(f"{[int(v) for v in box]} {text}"
                                 for box, text in sheet.rows))
    lines += [f"Set by hand, but fitting no longer: {what}"
              for what in sheet.lost]
    return "\n".join(lines)


def set_outline(book: str, chapters: list[str] | None = None, *, why: str,
                automatic: bool = False) -> str:
    """Set the list of chapters of the EPUB, all of them at once, when
    structure shows it wrong. Each is written as structure gives it: the
    position of its first page in the scans, a colon and its title, such as
    "21: 1. How It Began", with a > in front for each level below the first
    (">35: ..." for a chapter in a part). A chapter begins at its title where
    the page has it, or else at the top of the page. *automatic* goes back to
    the chapters that are found. *why* goes into the journal."""
    import re
    _need_reason(why)
    if automatic == bool(chapters):
        raise Refused("Give either the chapters or automatic.")
    project = open_book(_folder(book))
    outline, above, last = [], 0, 0
    for text in chapters or []:
        match = re.fullmatch(r"\s*(>*)\s*(\d+)\s*:\s*(\S.*?)\s*", text)
        if not match:
            raise Refused(f"\u201c{text}\u201d is not written as 21: Title.")
        level = len(match[1]) + 1
        if level > above + 1:
            raise Refused(f"\u201c{text}\u201d is more than one level below the "
                          f"chapter before it.")
        position, page = _page(project, match[2])
        if page.get("is_blank") or page.get("left_out"):
            raise Refused(f"p.{position} is not in the book. Give the first "
                          f"page of \u201c{match[3]}\u201d that is.")
        if position < last:
            raise Refused(f"\u201c{match[3]}\u201d on p.{position} comes after a "
                          f"chapter on p.{last}. List them in the order of "
                          f"the book.")
        above, last = level, position
        outline.append({"title": match[3], "page": page["filename"],
                        "level": level})
    store_outline(project["input_dir"], None if automatic else outline)
    did = "chapters: back to those that are found" if automatic \
        else f"set {len(outline)} chapters"
    record(project["input_dir"], did, why)
    return did


def set_details(book: str, *, why: str, title: str | None = None,
                author: str | None = None, language: str | None = None,
                isbn: str | None = None) -> str:
    """Set what the book is called and who wrote it, as its title page and the
    page with the copyright say: for the EPUB, and the title for the PDF too.
    *language* is a code such as en or de. What you leave out stays as it is.
    *why* goes into the journal."""
    import re
    _need_reason(why)
    given = {name: value for name, value in (
        ("title", title), ("author", author), ("language", language),
        ("isbn", isbn)) if value is not None}
    if not given:
        raise Refused("Give at least one of: title, author, language, isbn.")
    if language and not re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*",
                                     language):
        raise Refused(f"{language} is no code for a language. Give one such "
                      f"as en, de or pt-BR.")
    folder = open_book(_folder(book))["input_dir"]
    store_details(folder, **given)
    did = "set " + ", ".join(f"{name} to {value or '(nothing)'}"
                             for name, value in given.items())
    record(folder, did, why)
    return did


def set_lines(book: str, page: str, lines: str,
              role: Literal["text", "heading", "quote", "note", "skip",
                            "automatic"], *, why: str) -> str:
    """Say what printed lines of a page are in the EPUB, where structure shows
    them wrong. *lines* are their numbers, such as 3 or 12-15. heading: a
    heading inside a chapter. quote: a quotation set apart. note: footnotes; a
    line that begins with a number begins a new one. skip: left out, such as a
    running header or dirt. text: plain text after all. automatic: back to
    what is found. A line that is only misread is for correct_text instead.
    *why* goes into the journal."""
    _need_reason(why)
    project = open_book(_folder(book))
    position, entry = _page(project, page)
    text = _text(project, position, entry)
    numbers = _numbers(lines, len(text.raw))
    set_line_roles(project["input_dir"], entry["filename"], text.raw,
                   [n - 1 for n in numbers],
                   None if role == "automatic" else role)
    did = f"p.{position}, line {lines}: {role}"
    record(project["input_dir"], did, why, [entry["filename"]])
    return did + "".join(f"\n{n} {text.lines[n - 1]}" for n in numbers)


def set_pictures(book: str, page: str, *, why: str,
                 regions: list[str] | None = None,
                 automatic: bool = False) -> str:
    """Set which parts of a page go into the EPUB as pictures, all of them at
    once, where structure shows them wrong: a drawing, a photograph, or a
    table or formula that text can't show. Each region is left,top,right,bottom
    in the pixels of the finished page, as look shows them on its rulers. Text
    inside a region is left out of the running text. No regions: the page has
    no pictures. *automatic* goes back to what is found. *why* goes into the
    journal."""
    _need_reason(why)
    if automatic == (regions is not None):
        raise Refused("Give either the regions or automatic.")
    from PIL import Image
    from store.cache import ImageCache
    project = open_book(_folder(book))
    folder = project["input_dir"]
    position, entry = _page(project, page)
    pictures = None
    if not automatic:
        path = ImageCache(Path(folder) / ".unshelve").processed_path(
            entry["filename"])
        if not path.exists():
            raise Refused(f"p.{position} has not been processed.")
        with Image.open(path) as image:
            size = image.size
        pictures = {"size": list(size),
                    "boxes": [_region(r, size) for r in regions]}
    store_pictures(folder, entry["filename"], pictures)
    did = f"p.{position}, pictures: " + (
        "back to those that are found" if automatic else
        ", ".join(map(str, pictures["boxes"])) or "none")
    record(folder, did, why, [entry["filename"]])
    return did


def _numbers(lines: str, most: int) -> list[int]:
    """The numbers in a list such as 3,12-15."""
    chosen: set[int] = set()
    for part in str(lines).split(","):
        first, dash, last = (s.strip() for s in part.partition("-"))
        if not first.isdigit() or dash and not last.isdigit():
            raise Refused(f"{lines!r} is not a list of lines such as 3 or "
                          f"12-15.")
        chosen.update(range(int(first), int(last or first) + 1))
    if not chosen or min(chosen) < 1 or max(chosen) > most:
        raise Refused(f"The page has lines 1 to {most}.")
    return sorted(chosen)


def _region(text: str, size: tuple[int, int]) -> list[int]:
    try:
        left, top, right, bottom = (
            round(float(v)) for v in str(text).strip("[] ").split(","))
    except ValueError:
        raise Refused(f"{text!r} is not left,top,right,bottom.") from None
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise Refused(f"{text} is not inside the page, which has {size[0]} x "
                      f"{size[1]} pixels.")
    return [left, top, right, bottom]


def _shortened(text: str, most: int = 70) -> str:
    return text if len(text) <= most else text[:most].rstrip() + "\u2026"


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


# ── How the book is processed ─────────────────────────────────────────────────

def steps(book: str) -> str:
    """How the whole book is processed: for each step its tool and settings,
    who chose them and why, and which other tools and settings there are and
    what they are good for."""
    project = open_book(_folder(book))
    lines = []
    for cfg, shown in zip(project["stage_configs"],
                          recipe.describe(project)):
        lines.append(f"{shown['stage']}: {_step_text(cfg)}"
                     + (" (as for any book)" if shown["standard"] else ""))
        if shown["by_hand"]:
            lines.append("  Fixed by the user on every page: " + ", ".join(
                f"{one['name']}={_short(one['value'])}"
                for one in shown["by_hand"]))
        choice = shown["choice"]
        if choice:
            lines.append(f"  Chosen by {choice['by']}, {choice['at'][:10]}"
                         + (f": {choice['why']}" if choice["why"] else ""))
        if recipe.is_users(cfg):
            lines.append("  The user wants it so: leave it.")
        for tool in recipe.tools_for(shown["stage"]):
            lines.append(f"  - {tool['name']}: {tool['about']}")
            for spec in recipe.settings_for(tool):
                lines.append(f"      {spec['name']}, {recipe.values(spec)}, "
                             f"usually {_short(spec['default'])}: "
                             f"{spec['about']}")
    lines += [f"Fault of the step {_fault_line(project, fault)}"
              for fault in project["faults"]]
    return "\n".join(lines)


def sample(book: str, pages: str | None = None) -> Picture:
    """How pages come out with the steps as they are now, without processing
    the book: each page before the crop, with the crop box in red, and
    finished. Without *pages* it picks about a dozen that differ: openings of
    chapters, contents, index, footnotes, pictures, ordinary text. Up to 12
    positions such as 9,63 or 12-15; the fewer, the larger they are shown.
    Nothing is saved."""
    from agent.pictures import tried_sheet, tried_size
    from pipeline import trial
    project = open_book(_folder(book))
    looks: dict[int, str] = {}
    if pages is None:
        from pipeline.book.samples import pick
        looks = dict(pick(project))
        if not looks:
            raise Refused("The book has no pages to try the steps on.")
        pages = ",".join(map(str, looks))
    chosen = _to_try(project, pages)
    tried = trial.run(project, [p for _, p in chosen],
                      tried_size(len(chosen)))
    lines = []
    for (position, _), page in zip(chosen, tried):
        lines.append(f"p.{position}" + (
            f", {looks[position]}" if position in looks else "")
            + (f": crop box {[int(v) for v in page.now.crop_box]}"
               if page.now.crop_box else "")
            + "".join(f". FAILED: {what}" for what in page.now.failed))
    return Picture("\n".join(lines), tried_sheet(
        [(i, page) for (i, _), page in zip(chosen, tried)]))


def try_step(book: str, pages: str, step: str, *,
             tool: str | None = None, settings: dict | None = None,
             enabled: bool | None = None) -> Picture:
    """What another tool or other settings for one step would change, on up to
    12 pages. Nothing is saved. *settings* are added to those the step has;
    null gives one its usual value. The picture has the pages with the
    greatest differences: for the crop the present box in red and the one tried
    in blue, for other steps the page now and with the trial. The ocr step
    can't be tried."""
    from agent.pictures import MOST_COMPARED, comparison, tried_size
    from pipeline import trial
    project = open_book(_folder(book))
    chosen = _to_try(project, pages)
    if step == "ocr":
        raise Refused("The text recognition can't be tried here. Process the "
                      "book and look at read_text.")
    wanted = _wanted(find_stage(project, step), tool, settings, enabled)
    tried = trial.run(project, [p for _, p in chosen],
                      tried_size(min(len(chosen), MOST_COMPARED)),
                      wanted, step)
    lines = [f"{step}, now {_step_text(find_stage(project, step))}; "
             f"trial {_step_text(wanted)}"]
    differ = []
    for (position, _), page in zip(chosen, tried):
        apart = _apart(page, step)
        lines.append(f"p.{position}: " + (
            _difference(page, step) if apart else "no difference")
            + "".join(f". FAILED now: {what}" for what in page.now.failed)
            + "".join(f". FAILED in the trial: {what}"
                      for what in page.trial.failed))
        if apart:
            differ.append((apart, position, page))
    shown = sorted(sorted(differ, key=lambda one: -one[0])[:MOST_COMPARED],
                   key=lambda one: one[1])
    if len(shown) < len(differ):
        lines.append(f"The picture has the {len(shown)} that differ most.")
    if not shown:
        lines.append("The picture has the first page, which stays the same.")
        shown = [(0, chosen[0][0], tried[0])]
    return Picture("\n".join(lines), comparison(
        [(position, page) for _, position, page in shown], step))


def set_step(book: str, step: str, *, why: str,
             enabled: bool | None = None, tool: str | None = None,
             settings: dict | None = None, standard: bool = False,
             asked: bool = False) -> str:
    """Set how a step works on the whole book: turn it on or off, choose its
    *tool*, change its *settings* (steps lists both; null gives a setting its
    usual value), or with *standard* go back to what unshelve does on any book.
    Turning ocr on is needed for text, EPUB and a PDF that can be searched. For
    any other step, process every page afterwards. *why* goes into the journal
    and into the account of how the book was processed: say what you saw on
    which pages. What the user has chosen stays, unless they *asked* for the
    change."""
    _need_reason(why)
    if standard and (tool, settings, enabled) != (None, None, None):
        raise Refused("With standard there is nothing else to give.")
    if not standard and (tool, settings, enabled) == (None, None, None):
        raise Refused("Say whether to turn the step on or off, or which tool "
                      "or settings to use.")
    project = open_book(_folder(book))
    folder, cfg = project["input_dir"], find_stage(project, step)
    only_reading = step == "ocr" and tool is None and settings is None \
        and not standard
    if recipe.is_users(cfg) and not (only_reading or asked or user_at_work()):
        raise Refused(f"The user has chosen how the step {step} works. Leave "
                      f"it, or ask them.")
    if standard:
        standard_stage(folder, step, why, asked)
        did = ["back to the standard"]
    else:
        wanted = _wanted(cfg, tool, settings, enabled)
        set_stage(folder, step, enabled=enabled, tool_name=tool,
                  settings=settings, why=why, asked=asked)
        did = [f"tool {tool}"] if tool is not None else []
        did += [f"{name} {'as usual' if value is None else _short(value)}"
                for name, value in (settings or {}).items()]
        did += [] if enabled is None else ["on" if enabled else "off"]
        if recipe.settings_of(wanted) == recipe.settings_of(cfg) \
                and wanted["tool_name"] == cfg["tool_name"] \
                and wanted["enabled"] == cfg["enabled"]:
            did.append("as it was")
    record(folder, f"Whole book, {step}: {', '.join(did)}", why)
    after = "Process the book to read the text." if step == "ocr" else \
        "Process every page for this to take effect."
    return f"{step}: {', '.join(did)}. {after}"


def finish_setup(book: str, pages: str, *, why: str) -> str:
    """Record that the steps have been chosen for this book, also when all of
    them stay as for any book. *pages* are those you tried them on. *why* is
    for the user: in one or two plain sentences, what is special about this
    book's pages and what follows for its processing. The reason for each
    changed step belongs into set_step."""
    _need_reason(why)
    project = open_book(_folder(book))
    chosen = _pages(project, pages)
    listed = ", ".join(f"p.{i}" for i, _ in chosen)
    names = [page["filename"] for _, page in chosen]
    set_setup(project["input_dir"], names, why)
    record(project["input_dir"], f"Set up the steps for this book on {listed}",
           why, names)
    return "Recorded."


def report_fault(book: str, step: str, pages: str, *, saw: str) -> str:
    """Record what a step gets wrong on several pages of this book when no
    tool and no setting cures it, so that unshelve itself can be repaired. For
    a single page use raise_issue. *saw* says what goes wrong and what the
    pages have in common, for somebody who will look for the cause."""
    if not saw.strip():
        raise Refused("Say what goes wrong.")
    project = open_book(_folder(book))
    find_stage(project, step)
    chosen = _pages(project, pages)
    names = [page["filename"] for _, page in chosen]
    add_fault(project["input_dir"], step, names, saw)
    listed = ", ".join(f"p.{i}" for i, _ in chosen)
    record(project["input_dir"], f"Reported a fault of the step {step} on "
                                 f"{listed}", saw, names)
    return "Recorded for the user."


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
TOOLS = (guide, status, steps, sample, try_step, set_step, finish_setup,
         process, page_info, look, sheet, read_text,
         change_step, reset_page, mark_blank, accept, correct_text,
         structure, set_outline, set_details, set_lines, set_pictures,
         raise_issue, issues, close_issue, report_fault, export, journal,
         changes)
# These follow a job of the process they run in, which the command line
# itself does until the job ends
JOB_TOOLS = (progress, stop)
READ_ONLY = {guide, status, steps, sample, try_step, page_info, look, sheet,
             structure, issues, journal, changes, progress}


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


def _to_try(project: dict, pages: str) -> list[tuple[int, dict]]:
    chosen = [(i, page) for i, page
              in _pages(project, pages, _MOST_TRIED_PAGES)
              if not page.get("is_blank")]
    if not chosen:
        raise Refused("These pages are marked as blank.")
    return chosen


def _wanted(cfg: dict, tool: str | None, settings: dict | None,
            enabled: bool | None) -> dict:
    """The step with these changes (an entry of stage_configs)."""
    if (tool, settings, enabled) == (None, None, None):
        raise Refused("Give a tool, settings, or whether the step is on.")
    name = tool or cfg["tool_name"]
    if tool is not None or settings is not None:
        recipe.check(cfg["stage"], name, settings or {})
    same = name == cfg["tool_name"]
    design = {k: v for k, v in cfg["params"].items() if k == "book_design"}
    return {**cfg, "tool_name": name,
            "enabled": cfg.get("enabled", True) if enabled is None
            else enabled,
            "manual_params": cfg.get("manual_params") or {} if same else {},
            "params": {k: v for k, v in
                       {**(cfg["params"] if same else design),
                        **(settings or {})}.items() if v is not None}}


def _apart(page, step: str) -> float:
    """How much a trial changes on a page; 0: nothing to be seen."""
    now, new = page.now, page.trial
    if step == "crop" and now.crop_box and new.crop_box:
        return float(max(abs(a - b)
                         for a, b in zip(now.crop_box, new.crop_box)))
    return page.changed or float(now.failed != new.failed)


def _difference(page, step: str) -> str:
    before = page.now.values.get(step) or {}
    after = page.trial.values.get(step) or {}

    def shown(value) -> bool:
        return not isinstance(value, dict) and (
            not isinstance(value, (list, tuple))
            or all(map(_is_number, value)))
    parts = [f"{name} {_short(before.get(name))} -> {_short(after.get(name))}"
             for name in dict.fromkeys([*before, *after])
             if before.get(name) != after.get(name)
             and shown(before.get(name)) and shown(after.get(name))]
    if step != "crop":
        parts.append("another size of page" if page.close is None else
                     f"{max(0.1, 100 * page.changed):.1f}% of the page "
                     f"differs")
    return ", ".join(parts) or "differs"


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


def _is_note_number(project: dict, position: int, at: int, before: str,
                    after: str) -> bool:
    """Whether line *at* only gets the number of a footnote that is on the
    page: in the text where nothing refers to that footnote yet, or at the
    footnote itself, where the text or the footnote before it bears it out."""
    from pipeline.book.corrections import note_numbers_added
    from pipeline.book.layout import NOTE, book_layout, refers_to
    from store.cache import ImageCache
    added = note_numbers_added(before, after)
    if not added:
        return False
    layout = book_layout(project, ImageCache(Path(project["input_dir"])
                                             / ".unshelve"))
    sheet = next((s for s in layout.sheets if s.position == position), None)
    line = sheet and next((l for l in sheet.lines if l.n == at), None)
    if line is None:
        return False
    here = [n for n in layout.notes if layout.sheets[n.sheet] is sheet]

    def fits(number: str, starts: bool) -> bool:
        note = next((n for n in here if n.mark == number), None)
        if not starts:
            return note is not None and note.ref is None and line.role != NOTE
        if note:
            return note.parts[0][1][0] is line
        # The line was taken for a part of the footnote before, or for text
        before = next((n for n in here for _, lines in n.parts
                       if line in lines), None)
        return refers_to(sheet, number) or bool(
            before and before.mark == str(int(number) - 1))
    return any(fits(*one) for one in added)


def _refuse_doubling(line: str, wrong: str, right: str) -> None:
    """*right* sometimes goes on into the words beside *wrong*, up to the whole
    line, which would then be in the line twice."""
    before, after = line.split(wrong, 1)
    old, new = wrong.split(), right.split()
    runs = []
    if after[:1].isspace() or wrong[-1:].isspace():
        words = after.split()
        runs += [(words[:n], old[-n:], new[-n:])
                 for n in range(len(words), 0, -1)]
    if before[-1:].isspace() or wrong[:1].isspace():
        words = before.split()
        runs += [(words[-n:], old[:n], new[:n])
                 for n in range(len(words), 0, -1)]
    for words, was, becomes in runs:
        twice = " ".join(words)
        if words == becomes != was and any(map(str.isalnum, twice)):
            raise Refused(f"The line would then have \u201c{twice}\u201d "
                          f"twice, as it stands beside \u201c{wrong}\u201d "
                          f"already. Leave it out of what is right, or if the "
                          f"print has it twice, put it into what is wrong too.")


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
                 issue["state"], "  Waits for the user" + (
                     "" if issue["follow_up"] is None else
                     ", who has flagged it for follow-up" + (
                         f": {issue['follow_up']}" if issue["follow_up"]
                         else "")))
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
    on = [f"{cfg['stage']} ({_step_text(cfg)})"
          for cfg in project["stage_configs"] if cfg.get("enabled", True)]
    off = [cfg["stage"] for cfg in project["stage_configs"]
           if not cfg.get("enabled", True)]
    return f"Steps on: {', '.join(on)}" + (f"; off: {', '.join(off)}" if off else "")


def _step_text(cfg: dict) -> str:
    text = cfg["tool_name"] + "".join(
        f", {name}={_short(value)}"
        for name, value in recipe.settings_of(cfg).items())
    return text if cfg.get("enabled", True) else f"off ({text})"


def _fault_line(project: dict, fault: dict) -> str:
    positions = {page["filename"]: i
                 for i, page in enumerate(project["pages"], 1)}
    listed = ", ".join(f"p.{positions[name]}" for name in fault["pages"]
                       if name in positions)
    return f"{fault['step']} on {listed}: {fault['saw']}"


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
