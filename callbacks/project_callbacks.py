"""Callbacks: project load, save, and app initialisation."""
from __future__ import annotations
import threading
from pathlib import Path

from dash import callback, Output, Input, State, ctx, no_update

# Threading event: set = no thumbnail generation in progress (or done).
# cleared = generation running in background.
_thumb_done = threading.Event()
_thumb_done.set()

from config import CACHE_DIR_NAME, DEFAULT_PROJECT, DEFAULT_UI
from store.book import BookError, open_book, unprocessed_pages
from store.lock import BookBusy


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
    """Fires on every page load. A refresh returns to the open book as it is
    on disk, and to a run in progress."""
    from runtime import recall_open_book, run_status, running_book, same_folder
    input_dir, ui = recall_open_book()
    try:
        project = open_book(input_dir) if input_dir else None
    except (BookError, OSError):    # moved away, or its drive is gone
        project = None
    if project is None:
        return DEFAULT_PROJECT, DEFAULT_UI, no_update, no_update, no_update
    running = same_folder(running_book(), project["input_dir"])
    generating = not _thumb_done.is_set()
    return (project, {**DEFAULT_UI, **(ui or {})},
            run_status() if running else no_update, generating, not generating)


@callback(Input("store-ui", "data"), prevent_initial_call=True)
def cb_remember_ui(ui):
    """Keep the selected page and view for cb_init_app. Not on page load: the
    defaults it starts with would replace what cb_init_app is to restore."""
    from runtime import remember_open_book
    remember_open_book(ui=ui)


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
    return load_book(dir_path)


def load_book(dir_path: str | None) -> tuple:
    """Open the book in this folder: the values for cb_load_project's outputs.
    The last one says why it was not opened."""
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

    notices: list[str] = []
    try:
        project = open_book(p, notices)
    except (BookError, OSError) as exc:
        return _not_opened(str(exc))

    from runtime import remember_open_book
    ui = {**DEFAULT_UI, "selected_page_index": 0}
    remember_open_book(project["input_dir"], ui)

    # Tell the thumbnail Flask route where to find cached images for this project.
    from thumbnail_server import set_cache_dir
    set_cache_dir(p / CACHE_DIR_NAME)

    # Kick off thumbnail generation in the background so the UI returns
    # immediately.  The interval-thumb-poll interval drives page-strip
    # re-renders until all thumbnails have been written to the cache.
    _thumb_done.clear()
    threading.Thread(
        target=_thumb_worker,
        args=(project,),
        daemon=True,
    ).start()

    # Auto-process: run the full pipeline (default settings) on every page
    # that doesn't yet have a processed result, so thumbnails preview the
    # final output without any manual step.  Reuses the same background
    # executor + interval-pipeline polling as the "Apply all" button.
    # An empty list takes the previous book's notice off the screen
    notify = []
    pipeline_status = no_update
    if busy_with:
        pipeline_status = run_status()  # already under way: follow that run
    elif unprocessed_pages(project):
        # No toast here: the centred progress modal opens immediately and
        # already says what is happening.
        from runtime import submit_pipeline
        try:
            pipeline_status = submit_pipeline(p, only_new=True)
        except BookBusy as exc:
            notify = _toast(str(exc), "warning")
    else:
        notify = _toast(f"Loaded {len(project['pages'])} pages from {p.name}", "success")
    if notices:
        notify = _toast(" ".join(notices), "warning")

    # store-loading=True, enable the poll interval; close any open section
    accordion = {"expanded": None}
    return (project, ui, {"display": "none"}, notify,
            True, False, pipeline_status, accordion, "")


def _not_opened(message: str) -> tuple:
    """cb_load_project's result when nothing was opened: the dialog stays,
    showing *message*."""
    return (no_update,) * 8 + (message,)


def _ensure_thumbnails(project: dict) -> None:
    from store.cache import ImageCache, load_image
    from config import images_dir
    input_dir = Path(project["input_dir"])
    img_dir = images_dir(input_dir)
    cache = ImageCache(input_dir / CACHE_DIR_NAME)
    for page in project["pages"]:
        if page.get("is_blank"):
            continue
        filename = page["filename"]
        thumb_p = cache.thumb_path(filename)
        if thumb_p.exists():
            continue
        raw = img_dir / filename
        if not raw.exists():
            continue
        try:
            img = load_image(raw)
            cache.save_thumbnail(filename, img)
        except Exception:
            pass


def _thumb_worker(project: dict) -> None:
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
    """Every change is on disk as soon as it is made (store.book); the button
    only says so."""
    if not project_data or not project_data.get("input_dir"):
        return _toast("No project to save.", "warning")
    return _toast("Saved. Changes are saved as you make them.", "success")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _toast(message: str, kind: str = "info") -> list:
    from dash import html
    from uuid import uuid4
    # Unique key: React must MOUNT a fresh node for every toast, or the
    # CSS auto-dismiss animation (10 s, see .notify-toast) would not
    # restart when one toast replaces another of the same kind.
    return [html.Div(message, className=f"notify-toast {kind}",
                     key=uuid4().hex)]
