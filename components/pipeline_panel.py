"""Pipeline panel — right column with step-through runner and stage accordion."""
from __future__ import annotations
from dash import html, dcc
import dash_mantine_components as dmc

from config import STAGE_ORDER, STAGE_DISPLAY_NAMES, STAGE_DESCRIPTIONS


def build_pipeline_layout() -> html.Div:
    """Static shell; dynamic content updated by rendering callbacks."""
    return html.Div([
        html.Div("PIPELINE", className="pipeline-header"),
        html.Div([
            _build_step_runner_shell(),
            html.Div(id="stage-accordion", children=[]),
        ], className="pipeline-scroll"),
    ], className="pipeline-outer")


def _build_step_runner_shell() -> html.Div:
    """Step-through runner section (top of pipeline panel)."""
    return html.Div([
        html.Div(id="step-through-track", className="step-track", children=[]),
        html.Div([
            html.Button("↺ Reset", id="btn-step-reset",
                        className="btn btn-sm", n_clicks=0),
            html.Button("▶ Run Stage", id="btn-step-advance",
                        className="btn btn-sm btn-accent", n_clicks=0),
            html.Span("", id="step-advance-label",
                      style={"fontSize": "11px", "color": "var(--muted)"}),
        ], className="step-runner-controls"),
    ], className="step-runner")


def make_step_track(stage_configs: list[dict], completed_idx: int) -> list:
    """Build the step-through track nodes."""
    enabled = [c for c in stage_configs if c.get("enabled", True)]
    if not enabled:
        return [html.Span("No enabled stages", style={"fontSize": "11px", "color": "var(--muted)"})]

    nodes = []
    for i, cfg in enumerate(enabled):
        if completed_idx == -1:
            node_class = "step-node dim"
        elif i < completed_idx:
            node_class = "step-node done"
        elif i == completed_idx:
            node_class = "step-node current"
        else:
            node_class = "step-node dim"

        short = STAGE_DISPLAY_NAMES.get(cfg["stage"], cfg["stage"])[:2].upper()
        nodes.append(html.Div(short, className=node_class,
                               title=STAGE_DISPLAY_NAMES.get(cfg["stage"], cfg["stage"])))
        if i < len(enabled) - 1:
            nodes.append(html.Div(className="step-connector"))

    return nodes


def make_stage_accordion(
    stage_configs: list[dict],
    registry_display_names: dict[str, list[dict]],
    expanded_stage: str | None = None,
    completed_stage: str | None = None,
) -> list:
    """Build the stage accordion rows from the current stage_configs."""
    sections = []
    for i, cfg in enumerate(stage_configs):
        stage = cfg["stage"]
        tool_name = cfg["tool_name"]
        enabled = cfg.get("enabled", True)
        params = cfg.get("params", {})

        is_expanded = (stage == expanded_stage)
        is_step_active = (stage == completed_stage)
        header_class = "stage-header" + (" step-active" if is_step_active else "")

        # Tool selector options
        tool_options = registry_display_names.get(stage, [])

        section = html.Div([
            # ── Section header ────────────────────────────────────────────────
            html.Div([
                # Info tooltip
                dmc.Tooltip(
                    label=STAGE_DESCRIPTIONS.get(stage, ""),
                    multiline=True,
                    w=220,
                    children=html.Span("ℹ", className="info-icon"),
                ),
                # Enable toggle
                html.Div(
                    [
                        html.Div(
                            html.Div(className="switch-thumb"),
                            className=f"switch-track {'on' if enabled else ''}",
                            id={"type": "stage-enable-track", "index": i},
                        ),
                    ],
                    id={"type": "stage-enable-toggle", "index": i},
                    n_clicks=0,
                    style={"cursor": "pointer"},
                ),
                # Stage name
                html.Span(
                    STAGE_DISPLAY_NAMES.get(stage, stage),
                    className=f"stage-name {'disabled' if not enabled else ''}",
                ),
                # Confidence chip (rendered blank here; updated by render callback)
                html.Span("", id={"type": "confidence-chip", "index": i},
                          className="confidence-chip confidence-none"),
                # Chevron
                html.Span("›", className=f"chevron {'open' if is_expanded else ''}",
                          id={"type": "stage-chevron", "index": i}),
            ], className=header_class,
               id={"type": "stage-header-click", "index": i},
               n_clicks=0),

            # ── Section body ──────────────────────────────────────────────────
            html.Div(
                _build_stage_body(i, stage, tool_name, tool_options, params),
                className=f"stage-body {'hidden' if not is_expanded else ''}",
                id={"type": "stage-body", "index": i},
            ),
        ], className="stage-section", id={"type": "stage-section", "index": i})

        sections.append(section)
    return sections


def _build_stage_body(
    stage_index: int,
    stage: str,
    tool_name: str,
    tool_options: list[dict],
    params: dict,
) -> list:
    """Build the expanded body of a stage accordion item."""
    children = []

    # Tool selector
    children.append(html.Div([
        html.Div("Tool", className="field-label"),
        dcc.Dropdown(
            id={"type": "stage-tool-select", "index": stage_index},
            className="field-select",
            options=tool_options,
            value=tool_name,
            clearable=False,
            searchable=False,
        ),
    ]))

    # Run buttons
    children.append(html.Div([
        html.Button("Run page",
                    id={"type": "run-page-btn", "index": stage_index},
                    className="btn btn-sm", n_clicks=0),
        html.Button("Run all",
                    id={"type": "run-all-btn", "index": stage_index},
                    className="btn btn-sm", n_clicks=0),
    ], className="run-btns"))

    return children
