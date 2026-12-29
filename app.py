"""Unshelve — Dash application entry point."""
from __future__ import annotations
import multiprocessing

# Import numpy before the server takes requests: callbacks import it lazily,
# and plotly reads it straight from sys.modules, so two concurrent first
# requests can otherwise see a partially initialized numpy module.
import numpy  # noqa: F401

# ── Dash / DMC imports ────────────────────────────────────────────────────────
import dash
from dash import Dash, dcc, html
import dash_mantine_components as dmc

# ── Local imports ─────────────────────────────────────────────────────────────
from config import (
    APP_TITLE, PORT, DEBUG,
    DEFAULT_PROJECT, DEFAULT_UI, DEFAULT_STEP_THROUGH,
    DEFAULT_PIPELINE_STATUS, DEFAULT_EXPORT_STATUS,
    PIPELINE_POLL_MS, EXPORT_POLL_MS, WATCH_MS,
)
from components.page_strip  import build_page_strip_layout
from components.editor_panel import build_editor_layout
from components.pipeline_panel import build_pipeline_layout
from components.export_panel import build_export_modal
from components.settings_panel import build_settings_modal
from components.progress_modal import build_progress_modal
from components.queue_panel import build_queue_modal

# ── Create Dash app ───────────────────────────────────────────────────────────
app = Dash(
    __name__,
    suppress_callback_exceptions=True,
    external_stylesheets=[
        "https://fonts.googleapis.com/css2?family=Courier+Prime:ital,wght@0,400;0,700;1,400&family=Special+Elite&display=swap"
    ],
    title=APP_TITLE,
    # No "Updating..." in the tab each time the app looks for changes
    update_title=None,
)
server = app.server  # Expose Flask server for production deployment

# What other processes are told while this one is changing a book
import store.lock
store.lock.holder_name = "the web app"
# Which code this process runs, asked before a later commit changes the answer
import version
version.loaded_commit()
STARTED_WITH = version.source_stamp()

# Register the thumbnail-serving route so callbacks can use URLs instead of
# base64 data-URIs (avoids re-reading every image file on every poll tick).
from thumbnail_server import register_thumb_route
register_thumb_route(server)


# ── Layout ────────────────────────────────────────────────────────────────────

def build_navbar() -> html.Div:
    return html.Div([
        html.Span(APP_TITLE, className="navbar-brand"),
        html.Span("", id="navbar-path", className="navbar-path"),
        html.Button("Open…", id="btn-open",   className="btn btn-sm", n_clicks=0),
        html.Button("Save",  id="btn-save",   className="btn btn-sm", n_clicks=0),
        html.Button("Queue", id="btn-queue",   className="btn btn-sm", n_clicks=0,
                    title="Let unshelve's agent work on books by itself"),
        html.Button("Settings", id="btn-settings", className="btn btn-sm", n_clicks=0),
        html.Button("Export ↗", id="btn-export", className="btn btn-sm btn-accent", n_clicks=0),
    ], className="navbar")


def build_status_bar() -> html.Div:
    return html.Div([
        html.Span("Pipeline:", style={"color": "var(--muted)"}),
        html.Span("idle", id="status-pipeline"),
        html.Span("|", className="status-sep"),
        html.Span("",   id="status-cache"),
        html.Span("|", className="status-sep"),
        html.Span("",   id="status-ocr"),
        html.Span("",   id="status-outdated",
                  style={"color": "var(--warning)", "marginLeft": "auto"}),
    ], className="status-bar")


def build_open_dialog() -> html.Div:
    return html.Div(
        id="open-dialog",
        className="open-dialog",
        style={"display": "none"},
        children=html.Div([
            html.Div("Open project directory", className="open-dialog-title"),
            dcc.Input(
                id="dir-input",
                type="text",
                className="field-input",
                placeholder="C:\\Users\\you\\my-book-scans",
                debounce=True,
                style={"width": "100%"},
            ),
            html.Div("", id="open-error", className="open-dialog-error"),
            html.Div([
                html.Button("Open", id="btn-open-confirm",
                            className="btn btn-accent", n_clicks=0),
                html.Button("Cancel", id="btn-open-cancel",
                            className="btn", n_clicks=0),
            ], style={"display": "flex", "gap": "8px", "justifyContent": "flex-end"}),
        ], className="open-dialog-box"),
    )


app.layout = dmc.MantineProvider(
    theme={
        "fontFamily": "Courier Prime, Courier New, monospace",
        "primaryColor": "orange",
        "colors": {},
    },
    children=html.Div([
        # ── dcc.Store components (client-side state) ──────────────────────────
        dcc.Store(id="store-project",         data=DEFAULT_PROJECT,         storage_type="memory"),
        dcc.Store(id="store-ui",              data=DEFAULT_UI,              storage_type="memory"),
        dcc.Store(id="store-step-through",    data=DEFAULT_STEP_THROUGH,    storage_type="memory"),
        dcc.Store(id="store-pipeline-status", data=DEFAULT_PIPELINE_STATUS, storage_type="memory"),
        dcc.Store(id="store-export-status",   data=DEFAULT_EXPORT_STATUS,   storage_type="memory"),
        dcc.Store(id="store-loading",         data=False,                   storage_type="memory"),
        dcc.Store(id="store-accordion",       data={"expanded": None}, storage_type="memory"),

        # Which issue the panel over the page shows, and in which state: it is
        # drawn anew only when that changes, or text being typed would be lost
        dcc.Store(id="store-issue-shown", data=None, storage_type="memory"),

        # [book folder, how often others changed it, announce it], as last shown
        dcc.Store(id="store-outside-changes", data=None, storage_type="memory"),

        # The queue's window: what it shows, and that a click changed something
        dcc.Store(id="store-queue-shown", data=None, storage_type="memory"),
        dcc.Store(id="store-queue-touched", data=None, storage_type="memory"),

        # ── Polling intervals ─────────────────────────────────────────────────
        dcc.Interval(id="interval-pipeline",  interval=PIPELINE_POLL_MS, disabled=True, n_intervals=0),
        dcc.Interval(id="interval-export",    interval=EXPORT_POLL_MS,   disabled=True, n_intervals=0),
        dcc.Interval(id="interval-thumb-poll", interval=500,             disabled=True, n_intervals=0),
        dcc.Interval(id="interval-watch",      interval=WATCH_MS,        n_intervals=0),

        # ── App-init trigger ──────────────────────────────────────────────────
        html.Div(id="_app-init", children="init", style={"display": "none"}),

        # ── Notification area ─────────────────────────────────────────────────
        html.Div(id="notify-area", className="notify-area", children=[]),

        # ── Shield while a page change is applied (callbacks/busy.py) ─────────
        html.Div(html.Div("Applying to this page…", className="edit-busy-label"),
                 id="edit-busy", className="edit-busy"),

        # ── Open dialog (modal overlay) ───────────────────────────────────────
        build_open_dialog(),

        # ── Export modal ──────────────────────────────────────────────────────
        build_export_modal(),

        # ── Settings modal ────────────────────────────────────────────────────
        build_settings_modal(),

        # ── Queue modal ───────────────────────────────────────────────────────
        build_queue_modal(),

        # ── Pipeline progress modal ───────────────────────────────────────────
        build_progress_modal(),

        # ── Main app shell ────────────────────────────────────────────────────
        html.Div([
            build_navbar(),
            html.Div([
                build_page_strip_layout(),
                build_editor_layout(),
                build_pipeline_layout(),
            ], className="main-content"),
            build_status_bar(),
        ], className="app-container"),
    ]),
)


# ── Register callbacks ────────────────────────────────────────────────────────
# Must be imported AFTER app is created so @callback registers to this app.
import callbacks.project_callbacks     # noqa: E402, F401
import callbacks.page_callbacks        # noqa: E402, F401
import callbacks.blank_callbacks       # noqa: E402, F401
import callbacks.issue_callbacks       # noqa: E402, F401
import callbacks.page_strip_callbacks  # noqa: E402, F401
import callbacks.editor_callbacks      # noqa: E402, F401
import callbacks.pipeline_callbacks    # noqa: E402, F401
import callbacks.poll_callbacks        # noqa: E402, F401
import callbacks.export_callbacks      # noqa: E402, F401
import callbacks.settings_callbacks    # noqa: E402, F401
import callbacks.queue_callbacks       # noqa: E402, F401
import callbacks.watch_callbacks       # noqa: E402, F401
callbacks.watch_callbacks.started_with = STARTED_WITH


# ── Update navbar path when project changes ───────────────────────────────────
from dash import callback, Output, Input

@callback(
    Output("navbar-path", "children"),
    Input("store-project", "data"),
)
def cb_update_navbar_path(project):
    return (project or {}).get("input_dir") or ""


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Required on Windows for ProcessPoolExecutor in spawned processes
    multiprocessing.freeze_support()
    # The books of the queue are worked on for as long as the app runs
    from agent.queue_worker import Keeper
    Keeper().start()
    app.run(debug=DEBUG, port=PORT, use_reloader=False)
