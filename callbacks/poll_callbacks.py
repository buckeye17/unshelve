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
    State("store-project",         "data"),
    prevent_initial_call=True,
)
def cb_poll_pipeline(n_intervals, status, project):
    """Apply the server-side progress snapshot to the client stores.

    runtime.poll_pipeline() owns the counting: it drains the queue into
    server-side state under a lock and returns absolute values.  This callback
    must never derive progress from its own (possibly stale) store State —
    interval ticks overlap in flight, and read-modify-write through the store
    silently loses completions."""
    if not (status or {}).get("running", False):
        raise PreventUpdate

    from runtime import poll_pipeline
    from store.project import store_transforms
    snapshot, results, page_numbers, blank_pages, margin_pages = poll_pipeline()

    pages = project.get("pages", [])
    proj_patch = Patch()
    for msg in results:
        page_index = msg["page_index"]
        transforms = msg.get("transforms", {})
        list_idx = next((i for i, p in enumerate(pages) if p["index"] == page_index), None)
        if list_idx is None:
            continue
        # Replace the page's values rather than merging: a stage that did not
        # run must not keep the values of an earlier run.
        proj_patch["pages"][list_idx]["transforms"] = \
            store_transforms(transforms)

    toast = no_update
    if margin_pages and status.get("margin_pages_applied", False):
        margin_pages = None   # already in the store; don't re-patch or re-toast
    if margin_pages:
        from callbacks.project_callbacks import _toast
        by_index = {p["index"]: i for i, p in enumerate(pages)}
        n_applied = 0
        for entry in margin_pages.get("results") or []:
            list_idx = by_index.get(entry["index"])
            if list_idx is None:
                continue
            transforms = pages[list_idx].get("transforms") or {}
            if transforms.get("margin"):
                proj_patch["pages"][list_idx]["transforms"]["margin"][
                    "params"]["pad_px"] = entry["pad_px"]
                n_applied += 1
            if entry.get("scale_params") and transforms.get("scale"):
                proj_patch["pages"][list_idx]["transforms"]["scale"][
                    "params"] = entry["scale_params"]
        design = margin_pages.get("design")
        if design:
            cfg_idx = next(
                (i for i, c in enumerate(project.get("stage_configs") or [])
                 if c.get("stage") == "margin"), None)
            if cfg_idx is not None:
                proj_patch["stage_configs"][cfg_idx]["params"]["book_design"] \
                    = design
        if n_applied:
            W, H = (margin_pages.get("design") or {}).get("canvas", ["?", "?"])
            toast = _toast(
                f"Margins normalised on {n_applied} page(s) — "
                f"all pages now share a {W}×{H} canvas.", "success")

    if blank_pages and status.get("blank_pages_applied", False):
        blank_pages = None    # already in the store; don't re-patch or re-toast
    if blank_pages:
        from callbacks.project_callbacks import _toast
        by_index = {p["index"]: i for i, p in enumerate(pages)}
        n_detected = 0
        for entry in blank_pages:
            list_idx = by_index.get(entry["index"])
            if list_idx is None:
                continue
            proj_patch["pages"][list_idx]["detected_blank"] = entry.get("detected_blank")
            proj_patch["pages"][list_idx]["blank_confidence"] = entry.get("confidence")
            if entry.get("detected_blank") and not pages[list_idx].get("is_blank"):
                n_detected += 1
        if n_detected:
            toast = _toast(
                f"{n_detected} page(s) look blank — review them in the page "
                f"strip and accept with the Blank button in the editor.",
                "warning")

    pn_applied = status.get("page_numbers_applied", False)
    if page_numbers and pn_applied:
        page_numbers = None   # already in the store; don't re-patch or re-toast
    if page_numbers:
        from callbacks.project_callbacks import _toast
        by_index = {p["index"]: i for i, p in enumerate(pages)}
        counts = {"verified": 0, "inferred": 0, "suspect": 0, "unknown": 0}
        for entry in page_numbers:
            list_idx = by_index.get(entry["index"])
            if list_idx is None:
                continue
            proj_patch["pages"][list_idx]["page_number"] = {
                "number": entry.get("number"), "kind": entry.get("kind"),
                "confidence": entry.get("confidence"),
                "status": entry.get("status", "unknown"),
            }
            counts[entry.get("status", "unknown")] = \
                counts.get(entry.get("status", "unknown"), 0) + 1
        # What the user cares about is page ORDER (no missing, duplicated
        # or misordered scans), which the number arithmetic proves for
        # verified and inferred pages and nothing else.
        confirmed = counts["verified"] + counts["inferred"]
        unconfirmed = counts["suspect"] + counts["unknown"]
        if unconfirmed:
            toast = _toast(
                f"Page order: {confirmed} of {confirmed + unconfirmed} "
                f"page(s) confirmed in sequence — {unconfirmed} need review "
                f"(use the Review filter in the page strip).", "warning")
        else:
            toast = _toast(
                f"Page order confirmed: all {confirmed} page(s) are in "
                f"sequence with no gaps or duplicates.", "success")

    if snapshot["text_error"] and not status.get("text_error"):
        from callbacks.project_callbacks import _toast
        toast = _toast(snapshot["text_error"], "error")

    prog = status.get("progress", {})
    status_changed = (
        snapshot["done"] != prog.get("done", 0)
        or snapshot["total"] != prog.get("total", 0)
        or snapshot["running"] != status.get("running")
        or snapshot["errors"] != status.get("errors", [])
        or snapshot["phase"] != status.get("phase", "pages")
        or snapshot["verify_done"] != status.get("verify_done", 0)
        or snapshot["blank_done"] != status.get("blank_done", 0)
        or snapshot["margin_done"] != status.get("margin_done", 0)
        or snapshot["text_done"] != status.get("text_done", 0)
        or snapshot["text_total"] != status.get("text_total", 0)
        or snapshot["text_error"] != status.get("text_error")
        or snapshot["stage_done"] != status.get("stage_done", {})
    )
    if not results and not status_changed and page_numbers is None \
            and blank_pages is None and margin_pages is None:
        raise PreventUpdate

    status_patch = Patch()
    status_patch["progress"]["done"] = snapshot["done"]
    status_patch["progress"]["total"] = snapshot["total"]
    status_patch["running"] = snapshot["running"]
    status_patch["errors"] = snapshot["errors"]
    status_patch["phase"] = snapshot["phase"]
    status_patch["verify_done"] = snapshot["verify_done"]
    status_patch["verify_total"] = snapshot["verify_total"]
    status_patch["blank_done"] = snapshot["blank_done"]
    status_patch["blank_total"] = snapshot["blank_total"]
    status_patch["margin_done"] = snapshot["margin_done"]
    status_patch["margin_total"] = snapshot["margin_total"]
    for key in ("text_on", "text_done", "text_total", "text_error"):
        status_patch[key] = snapshot[key]
    status_patch["stages"] = snapshot["stages"]
    status_patch["stage_done"] = snapshot["stage_done"]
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
        return False, [], "", ""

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

    errors = ps.get("errors") or []
    error_txt = f"{len(errors)} page(s) failed" if errors else ""

    return True, bars, label, error_txt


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
