"""Callbacks: project load, save, and app initialisation."""
from __future__ import annotations
import threading
from pathlib import Path

from dash import callback, Output, Input, State, Patch, ctx, no_update
from dash.exceptions import PreventUpdate

# Threading event: set = no thumbnail generation in progress (or done).
# cleared = generation running in background.
_thumb_done = threading.Event()
_thumb_done.set()

from config import (
    DEFAULT_PROJECT, DEFAULT_UI, SUPPORTED_EXTENSIONS,
    CACHE_DIR_NAME, PROJECT_FILE_NAME, DEFAULT_STAGE_CONFIGS, STAGE_ORDER,
)
from store.project import Project


# ── App init ───────────────────────────────────────────────────────────────────

@callback(
    Output("store-project", "data"),
    Output("store-ui",      "data"),
    Output("store-pipeline-status", "data"),
    Output("store-loading",         "data"),
    Output("interval-thumb-poll",   "disabled"),
    Input("_app-init", "children"),
)
def cb_init_app(_):
    """Fires on every page load. A refresh returns to the open book as it
    was, unsaved changes included, and to a run in progress."""
    from runtime import recall_open_book, run_status, running_book, same_folder
    project, ui = recall_open_book()
    if not project or not Path(project["input_dir"]).is_dir():
        return DEFAULT_PROJECT, DEFAULT_UI, no_update, no_update, no_update
    # The browser may have missed the last results of a run
    from store.cache import ImageCache
    _hydrate_from_cache(
        project, ImageCache(Path(project["input_dir"]) / CACHE_DIR_NAME))
    running = same_folder(running_book(), project["input_dir"])
    generating = not _thumb_done.is_set()
    return (project, {**DEFAULT_UI, **(ui or {})},
            run_status() if running else no_update, generating, not generating)


@callback(
    Input("store-project", "data"),
    Input("store-ui",      "data"),
)
def cb_remember_open_book(project, ui):
    """Keep the server's copy of the open book for cb_init_app."""
    from runtime import remember_open_book
    if project and project.get("input_dir"):
        remember_open_book(project, ui)


# ── Open dialog toggle ─────────────────────────────────────────────────────────

@callback(
    Output("open-dialog", "style"),
    Input("btn-open", "n_clicks"),
    Input("btn-open-cancel", "n_clicks"),
    prevent_initial_call=True,
)
def cb_toggle_open_dialog(open_clicks, cancel_clicks):
    """The dialog also closes when a book has opened (cb_load_project); after
    a mistake it stays, so the path can be corrected."""
    trigger = ctx.triggered_id
    hidden = {"display": "none"}
    visible = {"display": "flex"}
    if trigger == "btn-open":
        return visible
    return hidden


# ── Load project ───────────────────────────────────────────────────────────────

@callback(
    Output("store-project",           "data",     allow_duplicate=True),
    Output("store-ui",                "data",     allow_duplicate=True),
    Output("open-dialog",             "style",    allow_duplicate=True),
    Output("notify-area",             "children", allow_duplicate=True),
    Output("store-loading",           "data",     allow_duplicate=True),
    Output("interval-thumb-poll",     "disabled", allow_duplicate=True),
    Output("store-pipeline-status",   "data",     allow_duplicate=True),
    Output("store-accordion",         "data",     allow_duplicate=True),
    Output("open-error",              "children"),
    Input("btn-open-confirm", "n_clicks"),
    Input("dir-input", "n_submit"),
    State("dir-input", "value"),
    prevent_initial_call=True,
)
def cb_load_project(n_clicks, n_submit=None, dir_path=None):
    # Windows' "Copy as path" puts quotes around the path
    dir_path = (dir_path or "").strip().strip('"\'').strip()
    if not dir_path:
        return _not_opened("Enter the folder that holds the book.")
    p = Path(dir_path)
    if not p.is_dir():
        return _not_opened(f"Folder not found: {dir_path}")

    from runtime import run_status, running_book, same_folder
    busy_with = running_book()
    if busy_with and not same_folder(busy_with, p):
        return _not_opened(f"Still processing {Path(busy_with).name}. "
                           f"Wait for it to finish, or stop it first.")

    # Collect image files — a book directory holds its scans in jpgs/;
    # a flat folder of images is also accepted.
    from config import images_dir
    img_dir = images_dir(p)
    images = sorted(
        [f for f in img_dir.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS],
        key=lambda x: x.name,
    )
    if not images:
        return _not_opened(f"No page images found in {img_dir}. The scans "
                           f"belong there or in a jpgs subfolder.")

    # Load or create project
    proj_file = p / PROJECT_FILE_NAME
    if proj_file.exists():
        try:
            project = Project.load(proj_file)
            _merge_missing_stages(project)
        except Exception:
            project = _new_project(str(p), images)
    else:
        project = _new_project(str(p), images)

    # Ensure pages match current directory contents
    existing_files = {pg.filename for pg in project.pages}
    new_files = [f for f in images if f.name not in existing_files]
    next_idx = max((pg.index for pg in project.pages), default=-1) + 1
    from store.project import Page
    for f in new_files:
        project.pages.append(Page(index=next_idx, filename=f.name))
        next_idx += 1

    # Tell the thumbnail Flask route where to find cached images for this project.
    from thumbnail_server import set_cache_dir
    set_cache_dir(Path(dir_path) / CACHE_DIR_NAME)

    # Kick off thumbnail generation in the background so the UI returns
    # immediately.  The interval-thumb-poll interval drives page-strip
    # re-renders until all thumbnails have been written to the cache.
    _thumb_done.clear()
    threading.Thread(
        target=_thumb_worker,
        args=(project,),
        daemon=True,
    ).start()

    project_dict = project.to_dict()

    # Auto-process: run the full pipeline (default settings) on every page
    # that doesn't yet have a processed result, so thumbnails preview the
    # final output without any manual step.  Reuses the same background
    # executor + interval-pipeline polling as the "Apply all" button.
    from store.cache import ImageCache
    cache = ImageCache(p / CACHE_DIR_NAME)
    _hydrate_from_cache(project_dict, cache)
    unprocessed = [
        pg for pg in project_dict["pages"]
        if not pg.get("is_blank") and not cache.processed_path(pg["filename"]).exists()
    ]
    # An empty list takes the previous book's notice off the screen
    notify = []
    if busy_with:
        pipeline_status = run_status()  # already under way: follow that run
    elif unprocessed:
        from runtime import submit_pipeline
        submit_pipeline(
            {**project_dict, "pages": unprocessed},
            project_dict["stage_configs"],
            scope="full_pipeline_all_pages",
            all_pages=project_dict["pages"],
        )
        pipeline_status = {
            "running": True,
            "scope": "full_pipeline_all_pages",
            "stage": None,
            "progress": {"done": 0, "total": len(unprocessed)},
            "errors": [],
        }
        # No toast here: the centred progress modal opens immediately and
        # already says what is happening.
    else:
        pipeline_status = no_update
        notify = _toast(f"Loaded {len(project.pages)} pages from {p.name}", "success")

    ui = {**DEFAULT_UI, "selected_page_index": 0}
    # store-loading=True, enable the poll interval; close any open section
    accordion = {"expanded": None}
    return (project_dict, ui, {"display": "none"}, notify,
            True, False, pipeline_status, accordion, "")


def _not_opened(message: str) -> tuple:
    """cb_load_project's result when nothing was opened: the dialog stays,
    showing *message*."""
    return (no_update,) * 8 + (message,)


def _hydrate_from_cache(project_dict: dict, cache) -> None:
    """Bring the pages up to date with what processing left on disk."""
    _hydrate_transforms_from_cache(project_dict, cache)
    _hydrate_blanks_from_cache(project_dict, cache)
    _hydrate_page_numbers_from_cache(project_dict, cache)


def _hydrate_blanks_from_cache(project_dict: dict, cache) -> None:
    """Fill the blank-page suggestions from cached *_blank.json files."""
    for pg in project_dict["pages"]:
        data = cache.load_blank(pg["filename"])
        if data and data.get("detected_blank") is not None:
            pg["detected_blank"] = data["detected_blank"]
            pg["blank_confidence"] = data.get("confidence")


def _hydrate_transforms_from_cache(project_dict: dict, cache) -> None:
    """Fill page transforms from cached *_transforms.json files.

    The cache is written together with the processed image, so it wins over
    the project file, which is only as new as the last Save. Without this,
    edits made after saving would show in the image but not in the pipeline
    panel, and the next "Apply all" would lose them."""
    from store.project import store_transforms
    for pg in project_dict["pages"]:
        if pg.get("is_blank"):
            continue
        try:
            cached = cache.load_transforms(pg["filename"])
        except Exception:
            continue
        if cached:
            pg["transforms"] = store_transforms(cached)


def _hydrate_page_numbers_from_cache(project_dict: dict, cache) -> None:
    """Fill page-number entries from cached *_pagenum.json detections, which
    are at least as new as the project file.  Re-runs only the (instant)
    continuity validation — no OCR; pages without a cached detection stay
    "unknown".  Until the pass has read most of the book (a run in progress,
    or one that was stopped) that would flag every page, so nothing is
    filled in then."""
    from pipeline.book.review import is_cover
    pages = project_dict["pages"]
    found = sum(cache.page_number_path(pg["filename"]).exists() for pg in pages)
    if found < 0.5 * len(pages):
        return
    candidates = []
    found_any = False
    for pg in pages:
        cands = []
        try:
            data = None if is_cover(pg) else cache.load_page_number(pg["filename"])
            cands = (data.get("candidates") or []) if data else []
        except Exception:
            pass
        found_any = found_any or bool(cands)
        candidates.append(cands)
    if not found_any:
        return
    from pipeline.book.page_numbers import (entries_for, resolve_page_numbers,
                                            store_page_number)
    for pg, entry in zip(pages, entries_for(
            pages, resolve_page_numbers(candidates))):
        pg["page_number"] = store_page_number(entry)


def _merge_missing_stages(project: Project) -> None:
    """Projects saved before a stage existed lack its config entry; splice
    missing stages in at their STAGE_ORDER position with default settings.
    An OCR stage still on its old, unused default moves to the new one."""
    from store.project import StageConfig
    for c in project.stage_configs:
        # The old default, never switched on; it needs a separate install
        if c.stage == "ocr" and not c.enabled and not c.params \
                and c.tool_name == "tesseract_tool":
            c.tool_name = "easyocr_tool"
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


def _new_project(input_dir: str, images: list[Path]) -> Project:
    from store.project import Page, StageConfig
    pages = [Page(index=i, filename=f.name) for i, f in enumerate(images)]
    stage_configs = [StageConfig(**cfg) for cfg in DEFAULT_STAGE_CONFIGS]
    return Project(input_dir=input_dir, pages=pages, stage_configs=stage_configs)


def _ensure_thumbnails(project: Project) -> None:
    if not project.input_dir:
        return
    from store.cache import ImageCache, load_image
    from config import images_dir
    input_dir = Path(project.input_dir)
    img_dir = images_dir(input_dir)
    cache = ImageCache(input_dir / CACHE_DIR_NAME)
    for page in project.pages:
        if page.is_blank:
            continue
        thumb_p = cache.thumb_path(page.filename)
        if thumb_p.exists():
            continue
        raw = img_dir / page.filename
        if not raw.exists():
            continue
        try:
            img = load_image(raw)
            cache.save_thumbnail(page.filename, img)
        except Exception:
            pass


def _thumb_worker(project: Project) -> None:
    """Background thread: generate thumbnails then signal completion."""
    try:
        _ensure_thumbnails(project)
    finally:
        _thumb_done.set()


# ── Thumbnail-generation poll ──────────────────────────────────────────────────

@callback(
    Output("store-loading",       "data",     allow_duplicate=True),
    Output("interval-thumb-poll", "disabled", allow_duplicate=True),
    Output("thumb-gen-indicator", "children"),
    Input("interval-thumb-poll",  "n_intervals"),
    prevent_initial_call=True,
)
def cb_thumb_poll(n_intervals):
    """Fires every 500 ms while thumbnails are being generated.
    Disables itself and clears the indicator once the background thread
    signals completion via _thumb_done."""
    if _thumb_done.is_set():
        # Generation finished — stop polling and clear the indicator
        return False, True, ""
    return True, False, "⏳ Generating previews…"


# ── Save project ───────────────────────────────────────────────────────────────

@callback(
    Output("notify-area",   "children", allow_duplicate=True),
    Input("btn-save", "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_save_project(n_clicks, project_data):
    if not project_data or not project_data.get("input_dir"):
        return _toast("No project to save.", "warning")

    try:
        project = Project.from_dict(project_data)
        proj_file = Path(project_data["input_dir"]) / PROJECT_FILE_NAME
        project.save(proj_file)
        return _toast("Saved.", "success")
    except Exception as exc:
        return _toast(f"Save failed: {exc}", "error")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _toast(message: str, kind: str = "info") -> list:
    from dash import html
    from uuid import uuid4
    # Unique key: React must MOUNT a fresh node for every toast, or the
    # CSS auto-dismiss animation (10 s, see .notify-toast) would not
    # restart when one toast replaces another of the same kind.
    return [html.Div(message, className=f"notify-toast {kind}",
                     key=uuid4().hex)]
