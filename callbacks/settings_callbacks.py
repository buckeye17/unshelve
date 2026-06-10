"""Callbacks: Settings panel (project-wide pipeline defaults).

Apply updates stage_configs (default tools + manual values) and reprocesses
all pages.  Cancel — explicit button, the modal's ✕, Escape, or a click
outside the panel — simply closes; nothing is read from the panel until
Apply, and the body is rebuilt from the store on every open, so unapplied
edits are discarded automatically.
"""
from __future__ import annotations
from pathlib import Path

from dash import callback, Output, Input, State, Patch, ctx, ALL, no_update
from dash.exceptions import PreventUpdate

from config import STAGE_ORDER


# ── Open: render the body from the current project and show the modal ─────────

@callback(
    Output("settings-modal",      "opened"),
    Output("settings-modal-body", "children"),
    Input("btn-settings", "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_open_settings(n_clicks, project):
    if not n_clicks:
        raise PreventUpdate
    from components.settings_panel import make_settings_body
    from pipeline.registry import display_names_for_stage, get_tool

    stage_configs = (project or {}).get("stage_configs", [])
    registry_names = {s: display_names_for_stage(s) for s in STAGE_ORDER}
    result_schemas = {}
    for i, cfg in enumerate(stage_configs):
        try:
            result_schemas[i] = get_tool(cfg["stage"], cfg["tool_name"]).get("result_schema", [])
        except KeyError:
            result_schemas[i] = []

    return True, make_settings_body(stage_configs, registry_names, result_schemas)


# ── Cancel ─────────────────────────────────────────────────────────────────────

@callback(
    Output("settings-modal", "opened", allow_duplicate=True),
    Input("settings-cancel", "n_clicks"),
    prevent_initial_call=True,
)
def cb_cancel_settings(n_clicks):
    if not n_clicks:
        raise PreventUpdate
    return False


# ── Apply ──────────────────────────────────────────────────────────────────────

def _collect_manual_params(param_states: list[dict]) -> dict[str, dict]:
    """Group the panel's manual-value inputs by stage.

    *param_states* is ctx.states_list-style: [{"id": {...}, "value": v}, ...].
    Blank values mean automatic.  List-valued params arrive as "<name>:<j>"
    elements and are only kept when every element is filled in.
    """
    by_stage: dict[str, dict] = {}
    boxes: dict[tuple[str, str], dict[int, object]] = {}

    for item in param_states:
        comp_id = item["id"]
        value = item.get("value")
        stage, param = comp_id["stage"], comp_id["param"]
        if ":" in param:
            # Track blanks too: the panel renders every element of a box, so
            # completeness means none of its rendered inputs is blank.
            base, j = param.rsplit(":", 1)
            boxes.setdefault((stage, base), {})[int(j)] = value
        elif value is not None and value != "":
            by_stage.setdefault(stage, {})[param] = value

    for (stage, base), elements in boxes.items():
        values = [elements[j] for j in sorted(elements)]
        if all(v is not None and v != "" for v in values):
            by_stage.setdefault(stage, {})[base] = values
        # else: partially filled box → treated as automatic

    return by_stage


@callback(
    Output("store-project",         "data",     allow_duplicate=True),
    Output("settings-modal",        "opened",   allow_duplicate=True),
    Output("store-pipeline-status", "data",     allow_duplicate=True),
    Output("store-accordion",       "data",     allow_duplicate=True),
    Output("notify-area",           "children", allow_duplicate=True),
    Input("settings-apply", "n_clicks"),
    State({"type": "settings-tool",  "index": ALL}, "value"),
    State({"type": "settings-param", "stage": ALL, "param": ALL}, "value"),
    State("store-project",   "data"),
    State("store-accordion", "data"),
    prevent_initial_call=True,
)
def cb_apply_settings(n_clicks, tool_values, param_values, project, accordion_state):
    if not n_clicks or not project:
        raise PreventUpdate

    configs = [dict(c) for c in project.get("stage_configs", [])]

    # An expanded accordion section temporarily disables the stages below it;
    # restore those flags before the project-wide run so it uses the user's
    # real configuration, and collapse the accordion.
    saved = (accordion_state or {}).get("saved_enabled") or {}
    for j_str, was_enabled in saved.items():
        j = int(j_str)
        if j < len(configs):
            configs[j]["enabled"] = was_enabled
    accordion_reset = {"expanded": None, "saved_enabled": {}}

    for item in ctx.states_list[0]:
        idx = item["id"]["index"]
        value = item.get("value")
        if value and idx < len(configs):
            configs[idx]["tool_name"] = value

    manual_by_stage = _collect_manual_params(ctx.states_list[1])
    for cfg in configs:
        cfg["manual_params"] = manual_by_stage.get(cfg["stage"], {})

    p = Patch()
    p["stage_configs"] = configs

    # Reprocess every page with the new defaults
    if project.get("input_dir") and project.get("pages"):
        from runtime import submit_pipeline
        from callbacks.project_callbacks import _toast
        run_project = {**project, "stage_configs": configs}
        submit_pipeline(run_project, configs, scope="full_pipeline_all_pages")
        n_pages = len([pg for pg in project["pages"] if not pg.get("is_blank")])
        status = {
            "running": True,
            "scope": "full_pipeline_all_pages",
            "stage": None,
            "progress": {"done": 0, "total": n_pages},
            "errors": [],
        }
        notify = _toast(f"Settings applied — reprocessing {n_pages} pages…", "success")
    else:
        status, notify = no_update, no_update

    return p, False, status, accordion_reset, notify
