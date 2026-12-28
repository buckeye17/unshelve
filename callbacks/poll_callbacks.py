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
    Output("notify-area",          "children", allow_duplicate=True),
    Input("interval-pipeline", "n_intervals"),
    State("store-pipeline-status", "data"),
    prevent_initial_call=True,
)
def cb_poll_pipeline(n_intervals, status):
    """Apply the server-side progress snapshot to the client stores.

    runtime.poll_pipeline() owns the counting: it drains the queue into
    server-side state under a lock and returns absolute values.  This callback
    must never derive progress from its own (possibly stale) store State —
    interval ticks overlap in flight, and read-modify-write through the store
    silently loses completions.  It does not take the project as State either:
    that would upload the whole book twice a second."""
    if not (status or {}).get("running", False):
        raise PreventUpdate

    from callbacks.issue_callbacks import patch_issues
    from callbacks.project_callbacks import _toast
    from pipeline.book.page_numbers import store_page_number
    from runtime import poll_pipeline, run_layout
    snapshot, results, page_numbers, blank_pages, margin_pages = \
        poll_pipeline(status.get("results_seen", 0))
    layout = run_layout()
    place, accepted_blank = layout["positions"], layout["blank"]

    proj_patch = Patch()
    # A page can come up more than once; only its latest values matter.
    # They replace the page's values rather than merging: a stage that did
    # not run must not keep the values of an earlier run.
    for index, transforms in {r["page_index"]: r["transforms"]
                              for r in results}.items():
        if index in place:
            proj_patch["pages"][place[index]]["transforms"] = transforms

    toast = no_update
    if margin_pages and status.get("margin_pages_applied", False):
        margin_pages = None   # already in the store; don't re-patch or re-toast
    if margin_pages:
        design, n_changed = margin_pages["design"], margin_pages["changed"]
        if design and layout["margin_config"] is not None:
            proj_patch["stage_configs"][layout["margin_config"]]["params"][
                "book_design"] = design
        if n_changed:
            W, H = (design or {}).get("canvas", ["?", "?"])
            toast = _toast(
                f"Margins normalised on {n_changed} page(s) — "
                f"all pages now share a {W}×{H} canvas.", "success")

    if blank_pages and status.get("blank_pages_applied", False):
        blank_pages = None    # already in the store; don't re-patch or re-toast
    if blank_pages:
        n_detected = 0
        for entry in blank_pages:
            if entry["index"] not in place:
                continue
            page = proj_patch["pages"][place[entry["index"]]]
            page["detected_blank"] = entry.get("detected_blank")
            page["blank_confidence"] = entry.get("confidence")
            if entry.get("detected_blank") \
                    and entry["index"] not in accepted_blank:
                n_detected += 1
        if n_detected:
            toast = _toast(
                f"{n_detected} page(s) look blank — review them in the page "
                f"strip and accept with the Blank button in the editor.",
                "warning")

    if page_numbers and status.get("page_numbers_applied", False):
        page_numbers = None   # already in the store; don't re-patch or re-toast
    if page_numbers:
        counts = {"verified": 0, "inferred": 0, "suspect": 0, "unknown": 0}
        duplicates = 0
        for entry in page_numbers:
            if entry["index"] not in place:
                continue
            stored = store_page_number(entry)
            proj_patch["pages"][place[entry["index"]]]["page_number"] = stored
            if entry.get("cover"):
                continue
            counts[stored["status"]] = counts.get(stored["status"], 0) + 1
            duplicates += stored["duplicate_of"] is not None
        # What the user cares about is page ORDER (no missing, duplicated
        # or misordered scans), which the number arithmetic proves for
        # verified and inferred pages and nothing else.
        confirmed = counts["verified"] + counts["inferred"]
        unconfirmed = counts["suspect"] + counts["unknown"]
        twice = (f" {duplicates // 2} page(s) were scanned twice."
                 if duplicates else "")
        if unconfirmed:
            toast = _toast(
                f"Page order: {confirmed} of {confirmed + unconfirmed} "
                f"page(s) confirmed in sequence — {unconfirmed} need review "
                f"(use the Review filter in the page strip).{twice}", "warning")
        else:
            toast = _toast(
                f"Page order confirmed: all {confirmed} page(s) are in "
                f"sequence with no gaps or duplicates.", "success")

    if not snapshot["running"] and layout["input_dir"]:
        # Pages whose text was read again can have put corrections in doubt
        raised = patch_issues(proj_patch, layout["input_dir"])
        if raised:
            toast = _toast(raised, "warning")

    if snapshot["cancelled"] and not snapshot["running"]:
        if snapshot["done"] < snapshot["total"]:
            text = (f"Stopped after {snapshot['done']} of {snapshot['total']} "
                    f"pages. The other pages are as they were; Apply all "
                    f"processes the whole book.")
        else:
            text = ("Stopped before the checks of the whole book (margins, "
                    "blanks, page numbers) were finished. Apply all runs "
                    "them again.")
        toast = _toast(text, "warning")

    if snapshot["text_error"] and not status.get("text_error"):
        toast = _toast(snapshot["text_error"], "error")

    # Everything the snapshot says goes into the status store as it is, except
    # the page count, which the store keeps under "progress".
    news = {**{k: v for k, v in snapshot.items() if k not in ("done", "total")},
            "progress": {"done": snapshot["done"], "total": snapshot["total"]}}
    changed = {k: v for k, v in news.items() if status.get(k) != v}
    if not changed.keys() - {"seconds_left"} and not results \
            and page_numbers is None and blank_pages is None \
            and margin_pages is None:
        raise PreventUpdate

    status_patch = Patch()
    for key, value in changed.items():
        status_patch[key] = value
    if margin_pages:
        status_patch["margin_pages_applied"] = True
    if blank_pages:
        status_patch["blank_pages_applied"] = True
    if page_numbers:
        # Acknowledge delivery: runtime re-reports the payload every poll
        # until a tick that applied it lands (responses can be aborted).
        status_patch["page_numbers_applied"] = True

    return proj_patch, status_patch, toast


# ── Pipeline progress modal (rendering callback — no prevent_initial_call) ────

def _progress_row(name: str, pct: float, active: bool):
    import dash_mantine_components as dmc
    return html.Div([
        html.Div(name, style={"width": "110px", "fontSize": "11px",
                              "color": "var(--muted)", "flexShrink": 0}),
        html.Div(dmc.Progress(value=pct, size="md",
                              striped=active, animated=active),
                 style={"flex": 1}),
    ], style={"display": "flex", "alignItems": "center", "gap": "10px",
              "marginBottom": "6px"})


@callback(
    Output("pipeline-progress-modal",  "opened"),
    Output("pipeline-progress-bars",   "children"),
    Output("pipeline-progress-label",  "children"),
    Output("pipeline-progress-errors", "children"),
    Output("btn-cancel-run",           "children"),
    Output("btn-cancel-run",           "disabled"),
    Input("store-pipeline-status", "data"),
)
def cb_render_progress_modal(status):
    """Show a blocking progress modal while a batch pipeline run is active:
    one bar per pipeline stage, plus one for each pass over the whole book.
    Re-fires on every poll tick (cb_poll_pipeline patches the status store)
    and closes itself when running flips to False."""
    from config import STAGE_DISPLAY_NAMES

    ps = status or {}
    if not ps.get("running"):
        return False, [], "", "", "Stop", False

    prog = ps.get("progress", {})
    done = prog.get("done", 0)
    total = prog.get("total", 0)
    phase = ps.get("phase", "pages")
    verifying = phase == "verifying"
    blanks = phase == "blanks"
    margins = phase == "margins"
    text = phase == "text"
    v_done = ps.get("verify_done", 0)
    v_total = ps.get("verify_total", 0)
    b_done = ps.get("blank_done", 0)
    b_total = ps.get("blank_total", 0)
    m_done = ps.get("margin_done", 0)
    m_total = ps.get("margin_total", 0)
    t_done = ps.get("text_done", 0)
    t_total = ps.get("text_total", 0)

    stages = ps.get("stages") or []
    stage_done = ps.get("stage_done") or {}
    bars = []
    for s in stages:
        pct = (stage_done.get(s, 0) / total * 100) if total else 0
        bars.append(_progress_row(
            STAGE_DISPLAY_NAMES.get(s, s.title()), pct,
            active=phase == "pages" and 0 < pct < 100))
    m_pct = (m_done / m_total * 100) if m_total else 0
    bars.append(_progress_row("Uniform margins", m_pct, active=margins))
    b_pct = (b_done / b_total * 100) if b_total else 0
    bars.append(_progress_row("Blank pages", b_pct, active=blanks))
    v_pct = (v_done / v_total * 100) if v_total else 0
    bars.append(_progress_row("Page numbers", v_pct, active=verifying))

    if ps.get("text_on"):
        t_pct = (t_done / t_total * 100) if t_total else 0
        bars.append(_progress_row("Text (OCR)", t_pct, active=text))

    if text:
        label = f"Reading text: {t_done} / {t_total} pages"
    elif verifying:
        label = f"Verifying page numbers: {v_done} / {v_total} pages"
    elif blanks:
        label = f"Detecting blank pages: {b_done} / {b_total} pages"
    elif margins:
        label = f"Normalising margins: {m_done} / {m_total} pages"
    else:
        label = f"Processing: {done} / {total} pages"
    stopping = bool(ps.get("cancelling"))
    left = ps.get("seconds_left")
    if left is not None and not stopping:
        label += f" — {_time_left(left)}"

    errors = ps.get("errors") or []
    error_txt = f"{len(errors)} page(s) failed" if errors else ""

    return (True, bars, label, error_txt,
            "Stopping…" if stopping else "Stop", stopping)


def _time_left(seconds: float) -> str:
    if seconds < 60:
        return "under a minute left in this step"
    minutes = round(seconds / 60)
    return f"about {minutes} minute{'s' if minutes != 1 else ''} left in this step"


@callback(
    Output("btn-cancel-run", "children", allow_duplicate=True),
    Output("btn-cancel-run", "disabled", allow_duplicate=True),
    Input("btn-cancel-run", "n_clicks"),
    prevent_initial_call=True,
)
def cb_cancel_run(n_clicks):
    """Pages already being worked on are finished, so this takes a moment;
    the poll reports when the run has ended."""
    if not n_clicks:
        raise PreventUpdate
    from runtime import cancel_pipeline
    cancel_pipeline()
    return "Stopping…", True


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
    if ps.get("running") and ps.get("phase") == "text":
        pipeline_txt = (f"Reading text: "
                        f"{ps.get('text_done', 0)}/{ps.get('text_total', 0)}")
    elif ps.get("running") and ps.get("phase") == "verifying":
        pipeline_txt = (f"Verifying page numbers: "
                        f"{ps.get('verify_done', 0)}/{ps.get('verify_total', 0)}")
    elif ps.get("running") and ps.get("phase") == "blanks":
        pipeline_txt = (f"Detecting blank pages: "
                        f"{ps.get('blank_done', 0)}/{ps.get('blank_total', 0)}")
    elif ps.get("running") and ps.get("phase") == "margins":
        pipeline_txt = (f"Normalising margins: "
                        f"{ps.get('margin_done', 0)}/{ps.get('margin_total', 0)}")
    elif ps.get("running"):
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

    # Cache status — counted from the store, never the disk: this fires on
    # every 500 ms tick, and per-page exists() calls stall for minutes when
    # the book lives on a network drive, starving the server's threads.
    pages = proj.get("pages", [])
    if proj.get("input_dir") and pages:
        processed_count = sum(
            1 for p in pages
            if not p.get("is_blank") and any((p.get("transforms") or {}).values())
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
    fmt = (status or {}).get("format", "")
    if not result.get("done"):
        if not result.get("progress"):
            raise PreventUpdate
        msg = html.Span(result["progress"], style={"color": "var(--text)"})
        return (no_update, *(msg if fmt == f else no_update
                             for f in ("pdf", "text", "epub")))

    if result.get("error"):
        msg = f"✗ Export failed: {result['error']}"
        color = "var(--error)"
    elif result.get("warning"):
        out = result.get("output_path")
        msg = "⚠ " + (f"Exported to {out}. " if out else "Nothing exported. ") \
            + result["warning"]
        color = "var(--warning)"
    else:
        out = result.get("output_path", "")
        msg = f"✓ Exported to {out}" if out else "✓ Export complete"
        color = "var(--success)"
    msg = html.Span(msg, style={"color": color})

    new_status = {"running": False, "format": fmt,
                  "output_path": result.get("output_path"), "error": result.get("error")}

    pdf_msg   = msg if fmt == "pdf"  else no_update
    text_msg  = msg if fmt == "text" else no_update
    epub_msg  = msg if fmt == "epub" else no_update

    return new_status, pdf_msg, text_msg, epub_msg
