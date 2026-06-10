"""Callbacks: dcc.Interval polling for pipeline and export background jobs."""
from __future__ import annotations

from dash import callback, Output, Input, State, Patch, ctx, html, no_update
from dash.exceptions import PreventUpdate

# Access the thumbnail-generation event from project_callbacks so the status
# bar can check it directly (avoids relying on store-loading propagation).
from callbacks.project_callbacks import _thumb_done


# ── Pipeline interval toggle ───────────────────────────────────────────────────

@callback(
    Output("interval-pipeline", "disabled"),
    Input("store-pipeline-status", "data"),
)
def cb_toggle_pipeline_interval(status):
    running = (status or {}).get("running", False)
    return not running


# ── Pipeline poll ──────────────────────────────────────────────────────────────

@callback(
    Output("store-project",        "data", allow_duplicate=True),
    Output("store-pipeline-status","data", allow_duplicate=True),
    Input("interval-pipeline", "n_intervals"),
    State("store-pipeline-status", "data"),
    State("store-project",         "data"),
    prevent_initial_call=True,
)
def cb_poll_pipeline(n_intervals, status, project):
    if not (status or {}).get("running", False):
        raise PreventUpdate

    from runtime import get_pipeline_queue
    q = get_pipeline_queue()

    proj_patch = Patch()
    status_patch = Patch()
    any_update = False
    done = False
    done_count = 0

    while True:
        try:
            msg = q.get_nowait()
        except Exception:
            break

        msg_type = msg.get("type")

        if msg_type == "page_done":
            page_index = msg["page_index"]
            transforms = msg.get("transforms", {})
            pages = project.get("pages", [])
            list_idx = next((i for i, p in enumerate(pages) if p["index"] == page_index), None)
            if list_idx is not None:
                for stage_name, result in transforms.items():
                    proj_patch["pages"][list_idx]["transforms"][stage_name] = {
                        "tool": result.get("tool_name"),
                        "params": result.get("params", {}),
                        "confidence": result.get("confidence"),
                        # True when a Settings-panel manual default was applied
                        "manual_override": result.get("manual_override", False),
                    }
            done_count += 1
            any_update = True

        elif msg_type == "page_error":
            status_patch["errors"].append(
                f"Page {msg.get('page_index')}: {msg.get('error', 'unknown error')}"
            )
            done_count += 1
            any_update = True

        elif msg_type == "done":
            done = True
            any_update = True

    new_done = status.get("progress", {}).get("done", 0) + done_count
    if done_count > 0:
        status_patch["progress"]["done"] = new_done

    # Also stop on count completion: the "done" message is consumed from the
    # queue before the HTTP response is applied client-side, so if that one
    # response is lost the run would otherwise show "running" forever.
    total = status.get("progress", {}).get("total", 0)
    if done or (total and new_done >= total):
        status_patch["running"] = False

    if not any_update:
        raise PreventUpdate

    return proj_patch, status_patch


# ── Render status bar (rendering callback — no prevent_initial_call) ──────────

@callback(
    Output("status-pipeline", "children"),
    Output("status-cache",    "children"),
    Output("status-ocr",      "children"),
    Input("store-pipeline-status",  "data"),
    Input("store-project",          "data"),
    Input("store-loading",          "data"),
    Input("interval-thumb-poll",    "n_intervals"),
)
def cb_render_status_bar(pipeline_status, project, loading, _thumb_tick):
    ps = pipeline_status or {}
    proj = project or {}

    # Pipeline status — check _thumb_done directly so every interval tick
    # reflects the real server-side state (store-loading alone isn't enough
    # because Dash may skip re-firing when the value doesn't change).
    if ps.get("running"):
        prog = ps.get("progress", {})
        done = prog.get("done", 0)
        total = prog.get("total", 0)
        scope = ps.get("scope", "")
        stage = ps.get("stage", "")
        label = stage.title() if stage else scope.replace("_", " ")
        pipeline_txt = f"Running {label}: {done}/{total}"
    elif not _thumb_done.is_set():
        pipeline_txt = "⏳ Generating previews…"
    else:
        pipeline_txt = "idle"

    # Cache status
    pages = proj.get("pages", [])
    input_dir = proj.get("input_dir")
    if input_dir and pages:
        from pathlib import Path
        from store.cache import ImageCache
        cache = ImageCache(Path(input_dir) / ".unshelve")
        processed_count = sum(
            1 for p in pages
            if not p.get("is_blank") and cache.processed_path(p["filename"]).exists()
        )
        cache_txt = f"Cache: {processed_count}/{len(pages)} processed"
    else:
        cache_txt = "Cache: —"

    # OCR tool
    stage_configs = proj.get("stage_configs", [])
    ocr_cfg = next((c for c in stage_configs if c["stage"] == "ocr"), None)
    ocr_txt = f"OCR: {ocr_cfg['tool_name']}" if ocr_cfg else "OCR: —"

    return pipeline_txt, cache_txt, ocr_txt


# ── Export interval toggle ─────────────────────────────────────────────────────

@callback(
    Output("interval-export", "disabled"),
    Input("store-export-status", "data"),
)
def cb_toggle_export_interval(status):
    running = (status or {}).get("running", False)
    return not running


# ── Export poll ────────────────────────────────────────────────────────────────

@callback(
    Output("store-export-status",  "data", allow_duplicate=True),
    Output("export-pdf-status",    "children"),
    Output("export-text-status",   "children"),
    Output("export-epub-status",   "children"),
    Input("interval-export", "n_intervals"),
    State("store-export-status",   "data"),
    prevent_initial_call=True,
)
def cb_poll_export(n_intervals, status):
    if not (status or {}).get("running", False):
        raise PreventUpdate

    from runtime import poll_export
    result = poll_export()
    if not result.get("done"):
        raise PreventUpdate

    fmt = (status or {}).get("format", "")
    if result.get("error"):
        msg = f"✗ Export failed: {result['error']}"
        color = "var(--error)"
    else:
        out = result.get("output_path", "")
        msg = f"✓ Exported to {out}" if out else "✓ Export complete"
        color = "var(--success)"

    new_status = {"running": False, "format": fmt,
                  "output_path": result.get("output_path"), "error": result.get("error")}

    pdf_msg   = msg if fmt == "pdf"  else no_update
    text_msg  = msg if fmt == "text" else no_update
    epub_msg  = msg if fmt == "epub" else no_update

    return new_status, pdf_msg, text_msg, epub_msg
