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
    Input("store-ui",             "data"),
    State("store-accordion",      "data"),
)
def cb_render_pipeline_panel(project, step_through, pipeline_status, ui, accordion_state):
    # A batch run patches the stores on every 500 ms poll tick; rebuilding
    # the whole accordion behind the blocking progress modal is wasted work.
    # When running flips False this Input fires once more for the final
    # render.
    if (pipeline_status or {}).get("running"):
        raise PreventUpdate
    from components.pipeline_panel import make_stage_accordion, make_step_track
    from pipeline.registry import display_names_for_stage, get_tool

    stage_configs = (project or {}).get("stage_configs", [])
    st_idx = (step_through or {}).get("completed_stage_index", -1)

    # Determine which stage is "current" for accordion highlight
    enabled = [c for c in stage_configs if c.get("enabled", True)]
    completed_stage = None
    if st_idx >= 0 and st_idx < len(enabled):
        completed_stage = enabled[st_idx]["stage"]

    registry_names = {s: display_names_for_stage(s) for s in STAGE_ORDER}

    # Selected page's stored transforms — the computed-value controls show
    # what was automatically chosen for this page.
    pages = (project or {}).get("pages", [])
    sel = (ui or {}).get("selected_page_index", 0)
    page_transforms = {}
    if pages and 0 <= sel < len(pages):
        page_transforms = pages[sel].get("transforms") or {}

    result_schemas = {}
    for i, cfg in enumerate(stage_configs):
        try:
            result_schemas[i] = get_tool(cfg["stage"], cfg["tool_name"]).get("result_schema", [])
        except KeyError:
            result_schemas[i] = []

    accordion = make_stage_accordion(
        stage_configs,
        registry_names,
        expanded_stage=completed_stage,
        completed_stage=completed_stage,
        expanded_index=(accordion_state or {}).get("expanded"),
        result_schemas=result_schemas,
        page_transforms=page_transforms,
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


# ── Track expanded section so re-renders don't collapse it ─────────────────────

def _expansion_update(idx: int, accordion_state: dict | None,
                      stage_configs: list[dict]) -> tuple[dict, dict]:
    """Pure expand/collapse logic.

    Expanding a section disables every stage below it (so previews show the
    pipeline only up to the stage being tuned), snapshotting their enabled
    flags.  Collapsing — or switching to another section — restores the
    snapshot first.  Returns (new accordion state, {stage index: enabled}).
    """
    state = accordion_state or {}
    current = state.get("expanded")
    saved = {int(k): v for k, v in (state.get("saved_enabled") or {}).items()}

    updates: dict[int, bool] = {}
    if current == idx:
        # Collapse: restore the enabled flags saved when it was expanded
        updates.update(saved)
        return {"expanded": None, "saved_enabled": {}}, updates

    # Fresh expand or switch: restore the previous snapshot first…
    updates.update(saved)
    # …then snapshot and disable everything below the newly expanded section
    new_saved = {}
    for j in range(idx + 1, len(stage_configs)):
        new_saved[str(j)] = updates.get(j, stage_configs[j].get("enabled", True))
        updates[j] = False
    return {"expanded": idx, "saved_enabled": new_saved}, updates


@callback(
    Output("store-accordion", "data"),
    Output("store-project",   "data", allow_duplicate=True),
    Input({"type": "stage-header-click", "index": ALL}, "n_clicks"),
    State("store-accordion", "data"),
    State("store-project",   "data"),
    prevent_initial_call=True,
)
def cb_track_expanded_stage(n_clicks_list, accordion_state, project):
    """Mirror header clicks into store-accordion.  cb_toggle_stage_expand gives
    the instant visual toggle; this store lets cb_render_pipeline_panel restore
    the open section when the accordion is rebuilt (slider edits, page switches,
    pipeline progress).  Also applies the disable-below/restore semantics of
    _expansion_update to the project's stage configs."""
    if not any(n_clicks_list or []):
        raise PreventUpdate
    trigger = ctx.triggered_id
    if not isinstance(trigger, dict):
        raise PreventUpdate

    configs = (project or {}).get("stage_configs", [])
    new_state, enabled_updates = _expansion_update(
        trigger["index"], accordion_state, configs)

    p = Patch()
    for j, enabled in enabled_updates.items():
        p["stage_configs"][j]["enabled"] = enabled
    return new_state, p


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
    Output("store-project", "data",     allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input({"type": "stage-tool-select", "index": ALL}, "value"),
    State("store-project", "data"),
    State("store-ui",      "data"),
    prevent_initial_call=True,
)
def cb_update_stage_tool(values, project, ui):
    """Switch a stage's tool and immediately re-run the selected page with it
    (automatic values), recomputing downstream stages — there is no per-page
    run button; tool and value changes apply directly."""
    trigger = ctx.triggered_id
    if not ctx.triggered or not isinstance(trigger, dict):
        raise PreventUpdate
    stage_index = trigger["index"]
    new_tool = ctx.triggered[0]["value"]
    if new_tool is None:
        raise PreventUpdate

    configs = (project or {}).get("stage_configs", [])
    if stage_index >= len(configs):
        raise PreventUpdate
    cfg = configs[stage_index]
    if cfg.get("tool_name") == new_tool:
        raise PreventUpdate  # re-render echo, not a user change

    p = Patch()
    p["stage_configs"][stage_index]["tool_name"] = new_tool

    sel = (ui or {}).get("selected_page_index", 0)
    pages = (project or {}).get("pages", [])
    runnable = (
        project.get("input_dir")
        and cfg.get("enabled", True)
        and 0 <= sel < len(pages)
        and not pages[sel].get("is_blank")
    )
    if not runnable:
        return p, no_update

    new_configs = [dict(c) for c in configs]
    new_configs[stage_index]["tool_name"] = new_tool

    from pipeline.runner import reapply_page_with_override
    from callbacks.project_callbacks import _toast
    page = pages[sel]
    try:
        # override_params=None → recompute this stage (with the new tool)
        new_transforms = reapply_page_with_override(
            Path(project["input_dir"]), page["filename"],
            new_configs, page.get("transforms") or {},
            cfg["stage"], None,
        )
    except Exception as exc:
        return p, _toast(f"Run with new tool failed: {exc}", "error")

    p["pages"][sel]["transforms"] = new_transforms
    _refresh_page_numbers(p, project)
    return p, no_update


# ── Manual override of a computed transform value ──────────────────────────────

def _refresh_page_numbers(proj_patch, project) -> None:
    """After a single-page edit, refresh page-number verification: the edited
    page's crop cache is now newer than its detection cache, so only that page
    re-OCRs (in the persistent verify worker process, keeping the OCR load
    out of the web server); everything else replays from cache, and the
    continuity statuses of the whole book are recomputed (pure arithmetic)."""
    try:
        from pipeline.runner import compute_page_numbers
        entries = compute_page_numbers(project["input_dir"], project.get("pages", []))
        for i, entry in enumerate(entries):
            proj_patch["pages"][i]["page_number"] = {
                "number": entry.get("number"), "kind": entry.get("kind"),
                "confidence": entry.get("confidence"),
                "status": entry.get("status", "unknown"),
            }
    except Exception:
        pass  # verification must never break a page edit


def _values_equal(a, b, tol: float = 1e-6, wrap: float | None = None) -> bool:
    """Numeric equality with tolerance; *wrap* compares cyclic values
    (e.g. wrap=360 makes 270 and -90 equal)."""
    try:
        diff = float(a) - float(b)
    except (TypeError, ValueError):
        return a == b
    if wrap:
        diff = diff % wrap
        diff = min(diff, wrap - diff)
    return abs(diff) <= tol


def _result_schema_spec(stage: str, tool_name: str, param: str) -> dict:
    from pipeline.registry import get_tool
    try:
        schema = get_tool(stage, tool_name).get("result_schema", [])
    except KeyError:
        return {}
    return next((s for s in schema if s["name"] == param), None) or {}


@callback(
    Output("store-project", "data",     allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input({"type": "result-param", "stage": ALL, "param": ALL, "control": ALL}, "value"),
    State("store-project", "data"),
    State("store-ui",      "data"),
    prevent_initial_call=True,
)
def cb_override_result_param(values, project, ui):
    """User adjusted a computed-value control: re-apply the pipeline for the
    selected page with the manual value (earlier stages replayed, later ones
    recomputed) and mark the stage as manually overridden.

    Also fires when the accordion re-renders (pattern-matching inputs entering
    the layout count as changes), so a no-op change must PreventUpdate."""
    trigger = ctx.triggered_id
    if not isinstance(trigger, dict) or not project or not project.get("pages"):
        raise PreventUpdate
    new_value = ctx.triggered[0]["value"]
    if new_value is None or new_value == "":
        # dmc.NumberInput reports "" while cleared
        raise PreventUpdate

    stage = trigger["stage"]
    param = trigger["param"]
    sel = (ui or {}).get("selected_page_index", 0)
    pages = project["pages"]
    if not (0 <= sel < len(pages)):
        raise PreventUpdate
    page = pages[sel]
    if page.get("is_blank") or not project.get("input_dir"):
        raise PreventUpdate

    cfg = next((c for c in project.get("stage_configs", [])
                if c["stage"] == stage), None)
    if cfg is None or not cfg.get("enabled", True):
        raise PreventUpdate

    entry = (page.get("transforms") or {}).get(stage) or {}
    stored_params = entry.get("params") or {}

    if ":" in param:
        # Element of a list-valued param, e.g. "crop_box:0"
        base, idx = param.rsplit(":", 1)
        idx = int(idx)
        stored_list = stored_params.get(base)
        if not isinstance(stored_list, (list, tuple)) or idx >= len(stored_list):
            raise PreventUpdate  # no baseline to edit one element of
        if _values_equal(stored_list[idx], new_value):
            raise PreventUpdate
        new_list = list(stored_list)
        new_list[idx] = new_value
        override = {base: new_list}
    else:
        spec = _result_schema_spec(stage, cfg["tool_name"], param)
        current = stored_params.get(param)
        if current is None:
            # Control was rendered with the schema default
            current = spec.get("default")
        if _values_equal(current, new_value, wrap=spec.get("wrap")):
            raise PreventUpdate
        override = {param: new_value}

    from pipeline.runner import reapply_page_with_override
    from callbacks.project_callbacks import _toast
    try:
        new_transforms = reapply_page_with_override(
            Path(project["input_dir"]), page["filename"],
            project.get("stage_configs", []),
            page.get("transforms") or {},
            stage, override,
        )
    except Exception as exc:
        return no_update, _toast(f"Manual adjust failed: {exc}", "error")

    p = Patch()
    p["pages"][sel]["transforms"] = new_transforms
    _refresh_page_numbers(p, project)
    return p, no_update


# ── Reset a manually overridden stage back to its automatic value ─────────────

@callback(
    Output("store-project", "data",     allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input({"type": "result-param-reset", "stage": ALL, "param": ALL}, "n_clicks"),
    State("store-project", "data"),
    State("store-ui",      "data"),
    prevent_initial_call=True,
)
def cb_reset_result_param(n_clicks_list, project, ui):
    """Recompute the stage's automatic values for the selected page and clear
    its manual_override flag (override_params=None → recompute)."""
    if not any(n_clicks_list or []):
        raise PreventUpdate
    trigger = ctx.triggered_id
    if not isinstance(trigger, dict) or not project or not project.get("pages"):
        raise PreventUpdate

    stage = trigger["stage"]
    sel = (ui or {}).get("selected_page_index", 0)
    pages = project["pages"]
    if not (0 <= sel < len(pages)):
        raise PreventUpdate
    page = pages[sel]
    if page.get("is_blank") or not project.get("input_dir"):
        raise PreventUpdate

    cfg = next((c for c in project.get("stage_configs", [])
                if c["stage"] == stage), None)
    if cfg is None or not cfg.get("enabled", True):
        raise PreventUpdate

    from pipeline.runner import reapply_page_with_override
    from callbacks.project_callbacks import _toast
    try:
        new_transforms = reapply_page_with_override(
            Path(project["input_dir"]), page["filename"],
            project.get("stage_configs", []),
            page.get("transforms") or {},
            stage, None,
        )
    except Exception as exc:
        return no_update, _toast(f"Reset failed: {exc}", "error")

    p = Patch()
    p["pages"][sel]["transforms"] = new_transforms
    _refresh_page_numbers(p, project)
    return p, no_update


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

    from config import images_dir
    img_dir = images_dir(input_dir)

    # Determine which image to feed into this stage
    if current_idx == -1:
        # Start from raw
        raw_path = img_dir / page["filename"]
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
                raw_path = img_dir / page["filename"]
                image = load_image(raw_path) if raw_path.exists() else None
        if image is None:
            raise PreventUpdate

    # Params of the stages already stepped through, for compute() context
    prior = {
        c["stage"]: (page.get("transforms", {}).get(c["stage"]) or {}).get("params", {})
        for c in enabled[:next_idx]
    }
    try:
        processed, result = apply_stage(
            image, cfg["stage"], cfg["tool_name"],
            cfg.get("params", {}),
            file_path=str(img_dir / page["filename"]),
            prior_transforms=prior,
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
