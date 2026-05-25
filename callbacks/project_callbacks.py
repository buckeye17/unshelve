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
    CACHE_DIR_NAME, PROJECT_FILE_NAME, DEFAULT_STAGE_CONFIGS,
)
from store.project import Project


# ── App init ───────────────────────────────────────────────────────────────────

@callback(
    Output("store-project", "data"),
    Output("store-ui",      "data"),
    Input("_app-init", "children"),
)
def cb_init_app(_):
    """Fire on initial load.  Attempt to restore last project from disk."""
    # For now simply return defaults; persistence could be added via a
    # known "last used" path stored in a local config file.
    return DEFAULT_PROJECT, DEFAULT_UI


# ── Open dialog toggle ─────────────────────────────────────────────────────────

@callback(
    Output("open-dialog", "style"),
    Input("btn-open", "n_clicks"),
    Input("btn-open-cancel", "n_clicks"),
    Input("btn-open-confirm", "n_clicks"),
    prevent_initial_call=True,
)
def cb_toggle_open_dialog(open_clicks, cancel_clicks, confirm_clicks):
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
    Input("btn-open-confirm", "n_clicks"),
    State("dir-input", "value"),
    prevent_initial_call=True,
)
def cb_load_project(n_clicks, dir_path):
    if not dir_path or not dir_path.strip():
        raise PreventUpdate

    dir_path = dir_path.strip()
    p = Path(dir_path)
    if not p.exists() or not p.is_dir():
        notify = _toast(f"Directory not found: {dir_path}", "error")
        return no_update, no_update, no_update, notify, no_update, no_update

    # Collect image files
    images = sorted(
        [f for f in p.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS],
        key=lambda x: x.name,
    )

    # Load or create project
    proj_file = p / PROJECT_FILE_NAME
    if proj_file.exists():
        try:
            project = Project.load(proj_file)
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
    ui = {**DEFAULT_UI, "selected_page_index": 0}
    notify = _toast(f"Loaded {len(project.pages)} pages from {p.name}", "success")
    # store-loading=True, enable the poll interval
    return project_dict, ui, {"display": "none"}, notify, True, False


def _new_project(input_dir: str, images: list[Path]) -> Project:
    from store.project import Page, StageConfig
    pages = [Page(index=i, filename=f.name) for i, f in enumerate(images)]
    stage_configs = [StageConfig(**cfg) for cfg in DEFAULT_STAGE_CONFIGS]
    return Project(input_dir=input_dir, pages=pages, stage_configs=stage_configs)


def _ensure_thumbnails(project: Project) -> None:
    if not project.input_dir:
        return
    from store.cache import ImageCache, load_image
    input_dir = Path(project.input_dir)
    cache = ImageCache(input_dir / CACHE_DIR_NAME)
    for page in project.pages:
        if page.is_blank:
            continue
        thumb_p = cache.thumb_path(page.filename)
        if thumb_p.exists():
            continue
        raw = input_dir / page.filename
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
    Output("save-confirm",  "children"),
    Output("save-confirm",  "style"),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("btn-save", "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_save_project(n_clicks, project_data):
    if not project_data or not project_data.get("input_dir"):
        return no_update, no_update, _toast("No project to save.", "warning")

    try:
        project = Project.from_dict(project_data)
        proj_file = Path(project_data["input_dir"]) / PROJECT_FILE_NAME
        project.save(proj_file)
        return "✓ Saved", {"color": "var(--success)", "fontSize": "11px"}, no_update
    except Exception as exc:
        return no_update, no_update, _toast(f"Save failed: {exc}", "error")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _toast(message: str, kind: str = "info") -> list:
    from dash import html
    return [html.Div(message, className=f"notify-toast {kind}")]
