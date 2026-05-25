"""Callbacks: pipeline panel rendering, stage config, run-page, step-through."""
from __future__ import annotations
from pathlib import Path

from dash import callback, Output, Input, State, Patch, ctx, ALL, MATCH, html, no_update
from dash.exceptions import PreventUpdate

from config import STAGE_ORDER, DEFAULT_PIPELINE_STATUS, DEFAULT_STEP_THROUGH


# ── Render pipeline panel (rendering callback — no prevent_initial_call) ───────

@callback(
    Output("stage-accordion",     "children"),
    Output("step-through-track",  "children"),
    Output("btn-step-advance",    "children"),
    Input("store-project",        "data"),
    Input("store-step-through",   "data"),
    Input("store-pipeline-status","data"),
)
def cb_render_pipeline_panel(project, step_through, pipeline_status):
    from components.pipeline_panel import make_stage_accordion, make_step_track
    from pipeline.registry import display_names_for_stage

    stage_configs = (project or {}).get("stage_configs", [])
    st_idx = (step_through or {}).get("completed_stage_index", -1)

    # Determine which stage is "current" for accordion highlight
    enabled = [c for c in stage_configs if c.get("enabled", True)]
    completed_stage = None
    if st_idx >= 0 and st_idx < len(enabled):
        completed_stage = enabled[st_idx]["stage"]

    registry_names = {s: display_names_for_stage(s) for s in STAGE_ORDER}

    accordion = make_stage_accordion(
        stage_configs,
        registry_names,
        expanded_stage=completed_stage,
        completed_stage=completed_stage,
    )

    track = make_step_track(stage_configs, st_idx)

    # Label for the advance button
    next_idx = st_idx + 1
    if next_idx < len(enabled):
        next_stage = enabled[next_idx]["stage"]
        btn_label = f"▶ Run {next_stage.title()}"
    elif st_idx == -1 and enabled:
        btn_label = f"▶ Run {enabled[0]['stage'].title()}"
    else:
        btn_label = "✓ All done"

    return accordion, track, btn_label


# ── Stage accordion: toggle expand ────────────────────────────────────────────

@callback(
    Output({"type": "stage-body",    "index": MATCH}, "className"),
    Output({"type": "stage-chevron", "index": MATCH}, "className"),
    Input({"type":  "stage-header-click", "index": MATCH}, "n_clicks"),
    State({"type":  "stage-body",    "index": MATCH}, "className"),
    prevent_initial_call=True,
)
def cb_toggle_stage_expand(n_clicks, current_class):
    if not n_clicks:
        raise PreventUpdate
    is_hidden = "hidden" in (current_class or "")
    if is_hidden:
        return "stage-body", "chevron open"
    return "stage-body hidden", "chevron"


# ── Stage enable/disable toggle ────────────────────────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Input({"type": "stage-enable-toggle", "index": ALL}, "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_toggle_stage_enabled(n_clicks_list, project):
    if not any(n_clicks_list or []):
        raise PreventUpdate
    stage_index = ctx.triggered_id["index"]
    configs = list(project.get("stage_configs", []))
    if stage_index >= len(configs):
        raise PreventUpdate
    enabled = configs[stage_index].get("enabled", True)
    p = Patch()
    p["stage_configs"][stage_index]["enabled"] = not enabled
    return p


# ── Stage tool selector ────────────────────────────────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Input({"type": "stage-tool-select", "index": ALL}, "value"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_update_stage_tool(values, project):
    if not ctx.triggered:
        raise PreventUpdate
    trigger = ctx.triggered_id
    if trigger is None:
        raise PreventUpdate
    stage_index = trigger["index"]
    new_tool = ctx.triggered[0]["value"]
    if new_tool is None:
        raise PreventUpdate
    p = Patch()
    p["stage_configs"][stage_index]["tool_name"] = new_tool
    return p


# ── Run a single page through a single stage ──────────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Input({"type": "run-page-btn", "index": ALL}, "n_clicks"),
    State("store-project", "data"),
    State("store-ui",      "data"),
    prevent_initial_call=True,
)
def cb_run_page_stage(n_clicks_list, project, ui):
    if not any(n_clicks_list or []):
        raise PreventUpdate
    if not project or not project.get("pages"):
        raise PreventUpdate

    stage_index = ctx.triggered_id["index"]
    stage_configs = project.get("stage_configs", [])
    if stage_index >= len(stage_configs):
        raise PreventUpdate

    cfg = stage_configs[stage_index]
    if not cfg.get("enabled", True):
        raise PreventUpdate

    sel = (ui or {}).get("selected_page_index", 0)
    page = project["pages"][sel]
    if page.get("is_blank"):
        raise PreventUpdate

    input_dir = Path(project["input_dir"])
    from store.cache import ImageCache, load_image
    from pipeline.runner import apply_stage

    cache = ImageCache(input_dir / ".unshelve")

    # Load image — use processed if available, else raw
    proc_path = cache.processed_path(page["filename"])
    raw_path = input_dir / page["filename"]
    if proc_path.exists():
        image = cache.load_image(proc_path)
    elif raw_path.exists():
        image = load_image(raw_path)
    else:
        raise PreventUpdate

    try:
        processed, result = apply_stage(
            image, cfg["stage"], cfg["tool_name"],
            cfg.get("params", {}), file_path=str(raw_path),
        )
    except Exception as exc:
        raise PreventUpdate

    # Save to cache
    cache.save_image(cache.stage_path(page["filename"], cfg["stage"]), processed)
    cache.save_image(cache.processed_path(page["filename"]), processed)
    cache.save_thumbnail(page["filename"], processed)

    p = Patch()
    p["pages"][sel]["transforms"][cfg["stage"]] = {
        "tool": result.get("tool_name"),
        "params": result.get("params", {}),
        "confidence": result.get("confidence"),
        "manual_override": False,
    }
    return p


# ── Run all pages through a single stage (batch) ──────────────────────────────

@callback(
    Output("store-pipeline-status", "data"),
    Input({"type": "run-all-btn", "index": ALL}, "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_start_stage_batch(n_clicks_list, project):
    if not any(n_clicks_list or []):
        raise PreventUpdate
    if not project or not project.get("pages") or not project.get("input_dir"):
        raise PreventUpdate

    stage_index = ctx.triggered_id["index"]
    stage_configs = project.get("stage_configs", [])
    if stage_index >= len(stage_configs):
        raise PreventUpdate

    cfg = stage_configs[stage_index]
    n_pages = len([p for p in project["pages"] if not p.get("is_blank")])

    from runtime import submit_stage_batch
    submit_stage_batch(project, cfg)

    return {
        "running": True,
        "scope": "single_stage_all_pages",
        "stage": cfg["stage"],
        "progress": {"done": 0, "total": n_pages},
        "errors": [],
    }


# ── Run full pipeline on all pages ────────────────────────────────────────────

@callback(
    Output("store-pipeline-status", "data", allow_duplicate=True),
    Input("btn-apply-all", "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_start_full_pipeline(n_clicks, project):
    if not n_clicks:
        raise PreventUpdate
    if not project or not project.get("pages") or not project.get("input_dir"):
        raise PreventUpdate

    stage_configs = project.get("stage_configs", [])
    n_pages = len([p for p in project["pages"] if not p.get("is_blank")])

    from runtime import submit_pipeline
    submit_pipeline(project, stage_configs, scope="full_pipeline_all_pages")

    return {
        "running": True,
        "scope": "full_pipeline_all_pages",
        "stage": None,
        "progress": {"done": 0, "total": n_pages},
        "errors": [],
    }


# ── Step-through: reset ────────────────────────────────────────────────────────

@callback(
    Output("store-step-through", "data"),
    Input("btn-step-reset", "n_clicks"),
    prevent_initial_call=True,
)
def cb_step_through_reset(n_clicks):
    return DEFAULT_STEP_THROUGH


# ── Step-through: advance one stage ───────────────────────────────────────────

@callback(
    Output("store-step-through", "data", allow_duplicate=True),
    Output("store-project",      "data", allow_duplicate=True),
    Input("btn-step-advance", "n_clicks"),
    State("store-step-through", "data"),
    State("store-project",      "data"),
    State("store-ui",           "data"),
    prevent_initial_call=True,
)
def cb_step_through_advance(n_clicks, step_through, project, ui):
    if not n_clicks:
        raise PreventUpdate
    if not project or not project.get("pages"):
        raise PreventUpdate

    stage_configs = project.get("stage_configs", [])
    enabled = [c for c in stage_configs if c.get("enabled", True)]
    if not enabled:
        raise PreventUpdate

    current_idx = (step_through or {}).get("completed_stage_index", -1)
    next_idx = current_idx + 1

    if next_idx >= len(enabled):
        # Already complete — do nothing
        raise PreventUpdate

    cfg = enabled[next_idx]
    sel = (ui or {}).get("selected_page_index", 0)
    page = project["pages"][sel]

    if page.get("is_blank"):
        # Just advance the counter
        sp = {"active": True, "completed_stage_index": next_idx}
        return sp, no_update

    input_dir = Path(project["input_dir"])
    from store.cache import ImageCache, load_image
    from pipeline.runner import apply_stage

    cache = ImageCache(input_dir / ".unshelve")

    # Determine which image to feed into this stage
    if current_idx == -1:
        # Start from raw
        raw_path = input_dir / page["filename"]
        if not raw_path.exists():
            raise PreventUpdate
        image = load_image(raw_path)
    else:
        prev_stage = enabled[current_idx]["stage"]
        prev_path = cache.stage_path(page["filename"], prev_stage)
        if prev_path.exists():
            image = cache.load_image(prev_path)
        else:
            proc = cache.processed_path(page["filename"])
            if proc.exists():
                image = cache.load_image(proc)
            else:
                raw_path = input_dir / page["filename"]
                image = load_image(raw_path) if raw_path.exists() else None
        if image is None:
            raise PreventUpdate

    try:
        processed, result = apply_stage(
            image, cfg["stage"], cfg["tool_name"],
            cfg.get("params", {}),
            file_path=str(input_dir / page["filename"]),
        )
    except Exception:
        raise PreventUpdate

    cache.save_image(cache.stage_path(page["filename"], cfg["stage"]), processed)
    # Update processed for later stages
    cache.save_image(cache.processed_path(page["filename"]), processed)

    pp = Patch()
    pp["pages"][sel]["transforms"][cfg["stage"]] = {
        "tool": result.get("tool_name"),
        "params": result.get("params", {}),
        "confidence": result.get("confidence"),
        "manual_override": False,
    }

    sp = {"active": True, "completed_stage_index": next_idx}
    return sp, pp
