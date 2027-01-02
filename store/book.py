"""The book on disk: the one place its state is read and changed.

The web app, the command line and an agent's tools all go through this
module. A decision (a blank page, a page marked as reviewed, a setting) is in
the book's project file when the call returns, so nothing depends on a browser
staying open, and nobody overwrites the others: each call changes only what it
is about, in the file as it is at that moment, holding the book's lock.

What processing computes for a page goes to the page cache together with its
image, and from there into the project file.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from config import (CACHE_DIR_NAME, DEFAULT_STAGE_CONFIGS, PROJECT_FILE_NAME,
                    RESCANS_SUBDIR, STAGE_ORDER, images_dir, images_in, scan_path)
from store import lock
from store.cache import ImageCache
from store.lock import BookBusy, book_lock
from store.project import Page, Project, StageConfig, store_transforms


class BookError(Exception):
    """The folder cannot be opened as a book. The text is for the user."""


# ── Opening ───────────────────────────────────────────────────────────────────

def open_book(input_dir, notices: list[str] | None = None) -> dict:
    """The book in *input_dir* as a plain project dict, brought up to date
    with its scans and with what processing left in the cache. Saves it too,
    unless something else is changing the book just now. What the user should
    know about it is added to *notices*. Raises BookError."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise BookError(f"Folder not found: {input_dir}")
    outside_changes(input_dir)      # count from here on
    scans = find_scans(input_dir)
    if not scans:
        raise BookError(f"No page images found in {images_dir(input_dir)}. The "
                        f"scans belong there or in a jpgs subfolder.")
    try:
        with book_lock(input_dir, "opening the book", wait=0):
            before = _read(input_dir, set_aside=True, notices=notices)
            project = _up_to_date(input_dir, before, scans)
            if project != before:
                _write(input_dir, project)
            return project
    except BookBusy:
        # New scans have to wait: they would shift the pages under the run
        # that is at work on them
        project = _read(input_dir)
        return _up_to_date(input_dir, project, [] if project else scans)


def find_scans(input_dir) -> list[Path]:
    """An image for each page: those in jpgs/, or in the folder itself, and
    those in rescans/ that are of no page there. The others in rescans/ are
    found by config.scan_path."""
    folder = images_dir(input_dir)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    first = images_in(folder)
    known = {f.stem.lower() for f in first}
    return sorted([*first, *(f for f in images_in(folder / RESCANS_SUBDIR)
                             if f.stem.lower() not in known)],
                  key=lambda f: f.name)


def new_project(input_dir, scans: list[Path]) -> Project:
    return Project(
        input_dir=str(input_dir),
        pages=[Page(index=i, filename=f.name) for i, f in enumerate(scans)],
        stage_configs=[StageConfig(**cfg) for cfg in DEFAULT_STAGE_CONFIGS])


def read_book(input_dir) -> dict:
    """The project dict as last saved. Quicker than open_book, which also
    looks for new scans and results."""
    project = _read(Path(input_dir))
    if project is None:
        return open_book(input_dir)
    project["input_dir"] = str(input_dir)
    return project


def kept_pages(project: dict) -> list[dict]:
    """The pages that belong to the book: all but those left out."""
    return [page for page in project["pages"] if not page.get("left_out")]


def unprocessed_pages(project: dict) -> list[dict]:
    """The pages a run still has to make an image for, also because they were
    scanned again."""
    cache = ImageCache(Path(project["input_dir"]) / CACHE_DIR_NAME)
    again = {page["filename"] for page in scanned_again(project)}
    return [page for page in kept_pages(project) if not page.get("is_blank")
            and (page["filename"] in again or
                 not cache.processed_path(page["filename"]).exists())]


def scanned_again(project: dict) -> list[dict]:
    """The pages with a scan in rescans/ that was not processed yet."""
    folder = project["input_dir"]
    there = {f.stem.lower() for f in images_in(
        images_dir(folder) / RESCANS_SUBDIR)}
    return [page for page in project["pages"]
            if Path(page["filename"]).stem.lower() in there
            and scan_path(folder, page["filename"]).parent.name == RESCANS_SUBDIR
            and is_new_scan(folder, page["filename"])]


# Seconds: some drives keep the time of a file only roughly
CLOCKS_DIFFER = 2


def is_new_scan(input_dir, filename: str) -> bool:
    """Whether the page's scan is another one than that which was processed."""
    scan = scan_path(input_dir, filename)
    cache = ImageCache(Path(input_dir) / CACHE_DIR_NAME)
    try:
        now = scan.stat().st_mtime
        # The pass that looks for blank pages notes which scan it looked at
        seen = (cache.load_blank(filename) or {}).get("mtime")
        if seen is not None:
            return abs(now - seen) > CLOCKS_DIFFER
        return scan.parent.name == RESCANS_SUBDIR \
            or now > cache.processed_path(filename).stat().st_mtime
    except OSError:
        return scan.exists()


def drop_choices(input_dir, filenames) -> None:
    """Forget what was set by hand on these pages, as their scans are others
    now. They are about to be processed."""
    with change(input_dir) as project:
        for name in filenames:
            page = find_page(project, name)
            page["transforms"], page["cropped_as"] = store_transforms({}), None


def _read(input_dir: Path, set_aside: bool = False,
          notices: list[str] | None = None) -> dict | None:
    """The project file's content; None without a (readable) one. A damaged
    file is renamed when *set_aside*, since the next save would replace it."""
    path = input_dir / PROJECT_FILE_NAME
    try:
        return Project.load(path).to_dict()
    except FileNotFoundError:
        return None
    except ValueError:      # not JSON, or not a project
        if set_aside:
            damaged = path.with_name("project.unshelve.damaged.json")
            path.replace(damaged)
            if notices is not None:
                notices.append(
                    f"The project file could not be read. It was kept as "
                    f"{damaged.name}, and the book starts with new settings.")
        return None


def _write(input_dir: Path, project: dict) -> None:
    with _seen_guard:
        key, count = _count_changes(input_dir)
        Project.from_dict(project).save(input_dir / PROJECT_FILE_NAME)
        _seen[key] = (_stamp(input_dir), count)


# ── Changes by others ─────────────────────────────────────────────────────────

# Folder -> (the project file as this process last saw or wrote it, how often
# it had become another one in between)
_seen: dict[str, tuple[tuple | None, int]] = {}
_seen_guard = threading.Lock()


def outside_changes(input_dir) -> int:
    """How often other processes have changed the book since this one first
    opened it. Cheap enough to ask every few seconds."""
    with _seen_guard:
        return _count_changes(Path(input_dir))[1]


def _count_changes(input_dir: Path) -> tuple[str, int]:
    key, now = os.path.normcase(os.path.abspath(input_dir)), _stamp(input_dir)
    known, count = _seen.get(key, (now, 0))
    count += now != known
    _seen[key] = (now, count)
    return key, count


def _stamp(input_dir: Path) -> tuple | None:
    try:
        stat = (input_dir / PROJECT_FILE_NAME).stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def _up_to_date(input_dir: Path, project: dict | None,
                scans: list[Path]) -> dict:
    if project is None:
        project = new_project(input_dir, scans).to_dict()
    # A copied or moved book still names the folder it came from
    model = Project.from_dict({**project, "input_dir": str(input_dir)})
    merge_missing_stages(model)
    add_scans(model, [scan.name for scan in scans])
    project = model.to_dict()
    hydrate_from_cache(project, ImageCache(input_dir / CACHE_DIR_NAME))
    return Project.from_dict(project).to_dict()


def add_scans(project: Project, names: list[str]) -> None:
    """Put scans that are new in the folder where their names belong, as a
    page that was missing usually comes later. The pages behind them move on,
    and what refers to a page by its place follows."""
    pages = project.pages
    known = {page.filename for page in pages}
    new = [name for name in names if name not in known]
    if not new:
        return
    before = {page.index: page for page in pages}
    places = {page.filename: i for i, page in enumerate(pages, 1)}
    for name in new:
        at = next((i for i, page in enumerate(pages) if page.filename > name),
                  len(pages))
        pages.insert(at, Page(index=0, filename=name))
    for i, page in enumerate(pages):
        page.index = i
    moved = {f"duplicate scan (p.{places[page.filename]})":
             f"duplicate scan (p.{page.index + 1})"
             for page in pages if page.filename in places}
    for page in pages:
        page.reviewed = [moved.get(reason, reason) for reason in page.reviewed]
        number = page.page_number
        if number and number.duplicate_of is not None:
            other = before.get(number.duplicate_of)
            number.duplicate_of = other.index if other else None


def merge_missing_stages(project: Project) -> None:
    """Projects saved before a stage existed lack its config entry; splice
    missing stages in at their STAGE_ORDER position with default settings.
    An OCR stage still on an old, unused default moves to the new one."""
    for c in project.stage_configs:
        # Earlier defaults, never switched on
        if c.stage == "ocr" and not c.enabled and not c.params \
                and c.tool_name in ("tesseract_tool", "easyocr_tool"):
            c.tool_name = "ppocr_tool"
    have = {c.stage for c in project.stage_configs}
    for default in DEFAULT_STAGE_CONFIGS:
        if default["stage"] in have:
            continue
        pos = STAGE_ORDER.index(default["stage"])
        insert_at = next(
            (i for i, c in enumerate(project.stage_configs)
             if c.stage in STAGE_ORDER and STAGE_ORDER.index(c.stage) > pos),
            len(project.stage_configs),
        )
        project.stage_configs.insert(insert_at, StageConfig(**default))


# ── What processing left on disk ──────────────────────────────────────────────

def hydrate_from_cache(project: dict, cache: ImageCache) -> None:
    """Bring the pages up to date with what processing left on disk."""
    _hydrate_transforms(project, cache)
    _hydrate_blanks(project, cache)
    _hydrate_page_numbers(project, cache)


def _hydrate_transforms(project: dict, cache: ImageCache) -> None:
    """Fill the pages' transforms, and the commit that made them, from cached
    *_transforms.json files.

    The cache is written together with the processed image, so it wins over
    the project file, which a run that was cut off never got to update."""
    for page in project["pages"]:
        if page.get("is_blank"):
            continue
        try:
            cached, commit = cache.load_page_result(page["filename"])
        except (OSError, ValueError):
            continue
        if cached:
            page["transforms"] = store_transforms(cached)
            page["commit"] = commit


def _hydrate_blanks(project: dict, cache: ImageCache) -> None:
    """Fill the blank-page suggestions from cached *_blank.json files."""
    for page in project["pages"]:
        data = cache.load_blank(page["filename"])
        if data and data.get("detected_blank") is not None:
            page["detected_blank"] = data["detected_blank"]
            page["blank_confidence"] = data.get("confidence")


def _hydrate_page_numbers(project: dict, cache: ImageCache) -> None:
    """Fill page-number entries from cached *_pagenum.json detections, which
    are at least as new as the project file.  Re-runs only the (instant)
    continuity validation — no OCR; pages without a cached detection stay
    "unknown".  Until the pass has read most of the book (a run in progress,
    or one that was stopped) that would flag every page, so nothing is
    filled in then."""
    from pipeline.book.page_numbers import (entries_for, resolve_page_numbers,
                                            store_page_number)
    from pipeline.book.review import is_cover
    pages = kept_pages(project)
    found = sum(cache.page_number_path(pg["filename"]).exists() for pg in pages)
    if found < 0.5 * len(pages):
        return
    candidates = []
    for page in pages:
        try:
            data = None if is_cover(page) \
                else cache.load_page_number(page["filename"])
        except (OSError, ValueError):
            data = None
        candidates.append((data or {}).get("candidates") or [])
    if not any(candidates):
        return
    first = next((i for i, page in enumerate(pages) if not is_cover(page)), 0)
    for page, entry in zip(pages, entries_for(
            pages, resolve_page_numbers(candidates, first=first))):
        page["page_number"] = store_page_number(entry)


# ── Changing ──────────────────────────────────────────────────────────────────

@contextmanager
def change(input_dir, doing: str = "saving a change"):
    """The project dict as it is on disk, to be changed in the block and
    saved at its end; nothing is saved when the block raises. Raises BookBusy
    while something else is changing the book."""
    input_dir = Path(input_dir)
    with book_lock(input_dir, doing):
        project = read_book(input_dir)
        yield project
        _write(input_dir, project)


def find_page(project: dict, filename: str) -> dict:
    for page in project["pages"]:
        if page["filename"] == filename:
            return page
    raise BookError(f"This book has no page {filename}.")


def find_stage(project: dict, stage: str) -> dict:
    for cfg in project["stage_configs"]:
        if cfg["stage"] == stage:
            return cfg
    raise BookError(f"There is no processing step {stage}.")


def set_blank(input_dir, filenames: list[str], is_blank: bool) -> None:
    """Say whether pages are blank; blank pages are left out of processing
    and come out empty."""
    from store.issues import settle_for_page
    with change(input_dir) as project:
        for filename in filenames:
            find_page(project, filename)["is_blank"] = is_blank
            if is_blank:
                settle_for_page(project, filename, ("text",),
                                "The page is marked as blank")


def set_left_out(input_dir, filename: str, left_out: bool) -> dict:
    """Leave a page out of the book, or take it back in. Its scan and all that
    is known about it stay. Returns the project, with the page order of the
    remaining pages checked again."""
    with change(input_dir) as project:
        _leave_out(project, filename, left_out)
    return project


def _leave_out(project: dict, filename: str, left_out: bool) -> None:
    from store.issues import settle_for_page
    page = find_page(project, filename)
    page["left_out"] = left_out
    if left_out:
        page["page_number"] = None
        settle_for_page(project, filename, ("text", "page", "duplicate scan"),
                        "The page is left out")
    for other in project["pages"]:      # one copy left is no duplicate
        number = other.get("page_number") or {}
        if left_out and number.get("duplicate_of") == page["index"]:
            number["duplicate_of"] = None
    _hydrate_page_numbers(project, ImageCache(
        Path(project["input_dir"]) / CACHE_DIR_NAME))


def set_reviewed(input_dir, filename: str, reasons: list[str]) -> None:
    """Accept these reasons for review on a page as it is now (none: take it
    back)."""
    with change(input_dir) as project:
        _accept_reasons(find_page(project, filename), reasons)


def _accept_reasons(page: dict, reasons: list[str]) -> None:
    from pipeline.book.review import shape
    page["reviewed"] = list(reasons)
    page["reviewed_as"] = shape(page) if reasons else None


def set_stage_enabled(input_dir, stage: str, enabled: bool,
                      why: str = "") -> None:
    set_stage(input_dir, stage, enabled=enabled, why=why)


def set_stage_tool(input_dir, stage: str, tool_name: str,
                   why: str = "") -> None:
    set_stage(input_dir, stage, tool_name=tool_name, why=why)


def set_stage(input_dir, stage: str, *, enabled: bool | None = None,
              tool_name: str | None = None, settings: dict | None = None,
              why: str = "", asked: bool = False) -> dict:
    """How the whole book goes through a stage, and who has decided it.
    *asked*: it is what the user wants, although an agent does it.
    *settings* are changed, those not named stay; None as a value goes back to
    the tool's own. With another tool the settings of the earlier one go, and
    the values set by hand for the whole book. Returns the stage's settings."""
    with change(input_dir) as project:
        cfg = find_stage(project, stage)
        if tool_name is not None:
            _use_tool(cfg, tool_name)
        if settings is not None:
            cfg["params"] = {name: value for name, value in
                             {**cfg["params"], **settings}.items()
                             if value is not None}
        if enabled is not None:
            cfg["enabled"] = enabled
        cfg["choice"] = _choice(why, asked)
        return cfg


def _use_tool(cfg: dict, tool_name: str) -> None:
    if cfg["tool_name"] != tool_name:
        # The margins of the book are no setting of the tool
        design = {name: value for name, value in cfg["params"].items()
                  if name == "book_design"}
        cfg.update(tool_name=tool_name, params=design, manual_params={})


def standard_stage(input_dir, stage: str, why: str = "",
                   asked: bool = False) -> dict:
    """Back to how unshelve does the stage on any book. Whether the text is
    read stays. Returns the stage's settings."""
    standard = next(c for c in DEFAULT_STAGE_CONFIGS if c["stage"] == stage)
    with change(input_dir) as project:
        cfg = find_stage(project, stage)
        design = {name: value for name, value in cfg["params"].items()
                  if name == "book_design"}
        cfg.update(tool_name=standard["tool_name"], params=design,
                   manual_params={}, choice=_choice(why, asked))
        if stage != "ocr":
            cfg["enabled"] = standard["enabled"]
        return cfg


def _choice(why: str = "", asked: bool = False) -> dict:
    return {"by": lock.holder_name,
            "by_user": asked or lock.user_at_work(),
            "at": _now(), "why": why.strip()}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def set_setup(input_dir, filenames: list[str], why: str) -> None:
    """The steps are chosen for the book as a whole, after a look at these
    pages."""
    from version import loaded_commit
    with change(input_dir) as project:
        for filename in filenames:
            find_page(project, filename)
        project["setup"] = {"by": lock.holder_name, "at": _now(),
                            "commit": loaded_commit(), "why": why.strip(),
                            "pages": filenames}


def add_fault(input_dir, stage: str, filenames: list[str], saw: str) -> None:
    """Note what a stage gets wrong on several pages (store.project.Fault). A
    later note about the same stage and pages replaces the earlier one."""
    from version import loaded_commit
    with change(input_dir) as project:
        find_stage(project, stage)
        for filename in filenames:
            find_page(project, filename)
        project["faults"] = [
            fault for fault in project["faults"]
            if fault["step"] != stage or set(fault["pages"]) - set(filenames)
        ] + [{"step": stage, "saw": saw.strip(), "pages": filenames,
              "by": lock.holder_name, "at": _now(),
              "commit": loaded_commit()}]


def set_stages(input_dir, tools: dict[str, str],
               manual_params: dict[str, dict]) -> list[dict]:
    """The Settings panel: each stage's tool, and the book-wide values set by
    hand (a stage without any goes back to automatic). Returns the new stage
    settings."""
    with change(input_dir) as project:
        for cfg in project["stage_configs"]:
            before = cfg["tool_name"], cfg["manual_params"]
            _use_tool(cfg, tools.get(cfg["stage"]) or cfg["tool_name"])
            cfg["manual_params"] = manual_params.get(cfg["stage"], {})
            if before != (cfg["tool_name"], cfg["manual_params"]):
                cfg["choice"] = _choice()
        return project["stage_configs"]


def set_outline(input_dir, chapters: list[dict] | None) -> None:
    """The chapters, each with title, page (a file name) and level; None goes
    back to those that are found."""
    with change(input_dir) as project:
        for chapter in chapters or []:
            find_page(project, chapter["page"])
        project["outline"] = chapters


def set_details(input_dir, **details: str) -> None:
    """What the book is called and who wrote it: title, author, language,
    isbn, for the files made of it."""
    with change(input_dir) as project:
        for name, value in details.items():
            if name not in ("title", "author", "language", "isbn"):
                raise BookError(f"A book has no detail {name}.")
            project["export_settings"]["epub"][name] = value.strip()


def set_line_roles(input_dir, filename: str, raw: list[str],
                   lines: list[int], role: str | None) -> None:
    """Say what printed lines are (one of pipeline.book.layout.ROLES), or with
    None leave it to be found. *raw* is every line of the page as the text
    recognition read it, *lines* are the numbers of those meant, from 0."""
    from pipeline.book.corrections import find_line
    with change(input_dir) as project:
        page = find_page(project, filename)
        kept = [entry for entry in page["roles"] if find_line(
            raw, entry["read"], None, entry["line"]) not in lines]
        new = [] if role is None else [
            {"read": raw[line], "line": line, "role": role} for line in lines]
        page["roles"] = sorted(kept + new, key=lambda entry: entry["line"])


def set_pictures(input_dir, filename: str, pictures: dict | None) -> None:
    """The pictures on a page: the size of the page and their boxes, as left,
    top, right, bottom. None goes back to those that are found."""
    with change(input_dir) as project:
        find_page(project, filename)["pictures"] = pictures


def set_margin_design(input_dir, design: dict) -> None:
    """The margins a run settled on, so that single pages edited later and
    the next run fit in with it."""
    with change(input_dir) as project:
        find_stage(project, "margin")["params"]["book_design"] = design


def store_page_result(input_dir, filename: str,
                      page_numbers: dict[str, dict] | None = None,
                      stage: str | None = None) -> dict:
    """After a page was processed again: take its values over from the cache,
    and with *page_numbers* (stored entries by file name) the whole book's
    page numbers. *stage* is the one that was changed on the page (None: all
    of them). Returns the project."""
    from pipeline.book.review import shape
    with change(input_dir) as project:
        page = find_page(project, filename)
        cache = ImageCache(Path(input_dir) / CACHE_DIR_NAME)
        cached, page["commit"] = cache.load_page_result(filename)
        page["transforms"] = store_transforms(cached)
        if stage in (None, "orientation", "deskew", "dewarp", "crop"):
            # Set by hand on the page as it is now, or not at all
            by_hand = (page["transforms"].get("crop") or {}).get(
                "manual_override")
            page["cropped_as"] = shape(page) if by_hand and stage else None
        for other in project["pages"]:
            if other["filename"] in (page_numbers or {}):
                other["page_number"] = page_numbers[other["filename"]]
        return project


def record_run(input_dir, record: dict | None) -> None:
    """After a run: take over what it left in the cache, and with *record*
    (version.run_record) note what processed the book."""
    with change(input_dir) as project:
        hydrate_from_cache(
            project, ImageCache(Path(input_dir) / CACHE_DIR_NAME))
        if record:
            project["processed"] = record
