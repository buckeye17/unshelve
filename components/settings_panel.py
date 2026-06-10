"""Settings panel — modal for project-wide pipeline defaults.

For every stage the user can pick the default tool and optionally pin manual
values for the stage's computed params (blank = automatic).  Apply updates the
project and reprocesses all pages; Cancel, the ✕ button, Escape, or clicking
outside the panel discards the edits (the body is rebuilt from the store on
every open).
"""
from __future__ import annotations
from dash import html
import dash_mantine_components as dmc

from config import STAGE_DISPLAY_NAMES


def build_settings_modal() -> dmc.Modal:
    """Static modal shell; the body is populated by cb_open_settings."""
    return dmc.Modal(
        id="settings-modal",
        title="Pipeline Settings",
        opened=False,
        size="lg",
        # closeOnClickOutside/Escape are Mantine defaults — both equal Cancel
        styles={
            "content": {"backgroundColor": "var(--surface)",
                        "color": "var(--text)"},
            "header":  {"backgroundColor": "var(--surface)",
                        "color": "var(--text)"},
        },
        children=[
            html.Div(id="settings-modal-body"),
            html.Div([
                html.Button("Apply", id="settings-apply",
                            className="btn btn-accent", n_clicks=0),
                html.Button("Cancel", id="settings-cancel",
                            className="btn", n_clicks=0),
            ], style={"display": "flex", "gap": "8px",
                      "justifyContent": "flex-end", "marginTop": "16px"}),
        ],
    )


def make_settings_body(stage_configs: list[dict],
                       registry_display_names: dict[str, list[dict]],
                       result_schemas: dict[int, list]) -> list:
    """One row per stage: tool selector + manual value inputs (blank = auto)."""
    rows = []
    for i, cfg in enumerate(stage_configs):
        stage = cfg["stage"]
        manual = cfg.get("manual_params") or {}

        controls = [html.Div([
            html.Div("Default tool", className="field-label"),
            dmc.Select(
                id={"type": "settings-tool", "index": i},
                data=registry_display_names.get(stage, []),
                value=cfg.get("tool_name"),
                allowDeselect=False,
                searchable=False,
                size="xs",
            ),
        ], style={"flex": "1", "minWidth": "180px"})]

        for spec in result_schemas.get(i, []):
            controls.append(_manual_value_field(stage, spec, manual))

        rows.append(html.Div([
            html.Div(STAGE_DISPLAY_NAMES.get(stage, stage),
                     style={"fontFamily": "var(--font-head)",
                            "fontSize": "12px", "width": "90px",
                            "flexShrink": "0", "paddingTop": "18px"}),
            html.Div(controls, style={"display": "flex", "gap": "10px",
                                      "flexWrap": "wrap", "flex": "1"}),
        ], style={"display": "flex", "gap": "8px", "padding": "8px 0",
                  "borderBottom": "1px solid var(--border)"}))

    rows.append(html.Div(
        "Manual values apply to every page; leave blank for automatic. "
        "Apply reprocesses all pages.",
        style={"fontSize": "10px", "color": "var(--muted)",
               "marginTop": "8px"},
    ))
    return rows


def _manual_value_field(stage: str, spec: dict, manual: dict):
    """Typed input(s) for one computed param; blank means automatic."""
    name = spec["name"]
    label = html.Div(spec.get("label", name), className="field-label")

    if spec.get("type") == "box":
        components = spec.get("components", [])
        stored = manual.get(name)
        values = stored if isinstance(stored, (list, tuple)) else [None] * len(components)
        inputs = [
            dmc.NumberInput(
                id={"type": "settings-param", "stage": stage,
                    "param": f"{name}:{j}"},
                value=values[j] if j < len(values) else None,
                placeholder="auto",
                min=0,
                hideControls=False,
                size="xs",
                w=80,
            )
            for j, _ in enumerate(components)
        ]
        return html.Div([label, html.Div(inputs, style={
            "display": "flex", "gap": "4px"})])

    return html.Div([label, dmc.NumberInput(
        id={"type": "settings-param", "stage": stage, "param": name},
        value=manual.get(name),
        placeholder="auto",
        step=spec.get("step"),
        allowNegative=spec.get("min", 0) < 0,
        decimalScale=3,
        hideControls=False,
        size="xs",
        w=110,
    )])
