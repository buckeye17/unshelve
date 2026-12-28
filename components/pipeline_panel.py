"""Pipeline panel — right column with step-through runner and stage accordion."""
from __future__ import annotations
from dash import html
import dash_mantine_components as dmc

from config import STAGE_ORDER, STAGE_DISPLAY_NAMES, STAGE_DESCRIPTIONS
from pipeline.registry import page_tool


def build_pipeline_layout() -> html.Div:
    """Static shell; dynamic content updated by rendering callbacks."""
    return html.Div([
        # The steps, or the list of what waits for the user
        dmc.SegmentedControl(
            id="side-view", value="pipeline", size="xs", fullWidth=True,
            data=[{"label": "Pipeline", "value": "pipeline"},
                  {"label": "Issues", "value": "issues"}],
            style={"margin": "6px 8px", "flexShrink": "0"},
        ),
        html.Div([
            _build_step_runner_shell(),
            html.Div(id="stage-accordion", children=[]),
        ], id="side-pipeline", className="pipeline-scroll"),
        html.Div(id="side-issues", className="pipeline-scroll",
                 style={"display": "none"}, children=[]),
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
    expanded_index: int | None = None,
    result_schemas: dict[int, list] | None = None,
    page_transforms: dict | None = None,
) -> list:
    """Build the stage accordion rows from the current stage_configs.

    *result_schemas* maps stage index → result_schema for the stage's current
    tool; *page_transforms* holds the selected page's stored transforms so the
    computed-value controls show what was automatically chosen for that page.
    *expanded_index* (user's last header click) wins over *expanded_stage*
    (step-through highlight) when present.
    """
    sections = []
    for i, cfg in enumerate(stage_configs):
        stage = cfg["stage"]
        enabled = cfg.get("enabled", True)
        params = cfg.get("params", {})
        transform_entry = (page_transforms or {}).get(stage) or {}
        tool_name = page_tool(cfg, transform_entry)

        if expanded_index is not None:
            is_expanded = (i == expanded_index)
        else:
            is_expanded = (stage == expanded_stage)
        is_step_active = (stage == completed_stage)
        header_class = "stage-header" + (" step-active" if is_step_active else "")

        # Confidence / manual-override chip
        chip_text, chip_class = "", "confidence-chip confidence-none"
        if transform_entry.get("manual_override"):
            chip_text, chip_class = "manual", "confidence-chip confidence-medium"
        elif transform_entry.get("confidence") is not None:
            c = float(transform_entry["confidence"])
            level = "high" if c >= 0.75 else ("medium" if c >= 0.4 else "low")
            chip_text, chip_class = f"{c:.0%}", f"confidence-chip confidence-{level}"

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
                # Confidence / manual chip for the selected page
                html.Span(chip_text, id={"type": "confidence-chip", "index": i},
                          className=chip_class),
                # Chevron
                html.Span("›", className=f"chevron {'open' if is_expanded else ''}",
                          id={"type": "stage-chevron", "index": i}),
            ], className=header_class,
               id={"type": "stage-header-click", "index": i},
               n_clicks=0),

            # ── Section body ──────────────────────────────────────────────────
            html.Div(
                _build_stage_body(
                    i, stage, tool_name, tool_options, params,
                    result_schema=(result_schemas or {}).get(i, []),
                    transform_entry=transform_entry,
                ),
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
    result_schema: list[dict] | None = None,
    transform_entry: dict | None = None,
) -> list:
    """Build the expanded body of a stage accordion item."""
    children = []

    # Tool selector
    children.append(html.Div([
        html.Div("Tool (this page)", className="field-label"),
        dmc.Select(
            id={"type": "stage-tool-select", "index": stage_index},
            data=tool_options,
            value=tool_name,
            allowDeselect=False,
            searchable=False,
            size="xs",
        ),
    # The key remounts the Select when its value changes from outside: pages
    # can differ in tool, and the component keeps showing its old label.
    ], key=f"tool-{stage}-{tool_name}"))

    # Computed-value controls: show what the tool chose for the selected page
    # and let the user override it (applies to the selected page only).
    if result_schema:
        entry_params = (transform_entry or {}).get("params") or {}
        manual = bool((transform_entry or {}).get("manual_override"))
        source = "manual" if manual else \
                 ("auto" if entry_params else "not yet run")
        children.append(html.Div([
            html.Span("Computed values", className="field-label"),
            html.Span(f" ({source})", style={"fontSize": "10px",
                                              "color": "var(--muted)"}),
        ], style={"marginTop": "8px"}))
        for spec in result_schema:
            children.append(_build_result_control(stage, spec, entry_params, manual))

    # No run buttons: the selected page re-runs automatically whenever the
    # tool or a computed value changes; project-wide defaults (all pages)
    # are applied from the Settings panel.
    return children


def _reset_button(stage: str, param: str, manual: bool) -> dmc.ActionIcon:
    """↺ back to the automatic value.  Resets the whole stage (recompute),
    so it is only active while the stage carries a manual override."""
    return dmc.ActionIcon(
        "↺",
        id={"type": "result-param-reset", "stage": stage, "param": param},
        variant="subtle",
        color="gray",
        size="sm",
        disabled=not manual,
        n_clicks=0,
    )


def _build_result_control(stage: str, spec: dict, entry_params: dict,
                          manual: bool = False) -> html.Div:
    """One control for a computed transform value, prefilled with the value
    chosen automatically for the selected page (schema default until run)."""
    name = spec["name"]
    value = entry_params.get(name, spec.get("default"))
    label = html.Div(spec.get("label", name), className="field-label")
    ctype = spec.get("type")

    if ctype == "slider":
        if value is not None and spec.get("wrap"):
            # Fold cyclic values into the slider range (e.g. 270° → -90°)
            value = (value - spec["min"]) % spec["wrap"] + spec["min"]
        marks = spec.get("marks")
        # The typed input is an alternative to dragging the slider: type an
        # exact value or nudge by one step with the stepper arrows.  It is
        # deliberately unclamped so values beyond the slider range work too.
        # Both controls share the same param — the override round-trip through
        # store-project re-renders them in sync.
        return html.Div([
            html.Div([
                label,
                html.Div([
                    _reset_button(stage, name, manual),
                    dmc.NumberInput(
                        id={"type": "result-param", "stage": stage,
                            "param": name, "control": "input"},
                        value=value,
                        step=spec.get("step"),
                        debounce=True,
                        hideControls=False,
                        allowNegative=spec["min"] < 0,
                        decimalScale=3,
                        size="xs",
                        w=90,
                    ),
                ], style={"display": "flex", "alignItems": "center",
                          "gap": "4px"}),
            ], style={"display": "flex", "justifyContent": "space-between",
                      "alignItems": "center", "gap": "8px"}),
            dmc.Slider(
                id={"type": "result-param", "stage": stage,
                    "param": name, "control": "slider"},
                min=spec["min"], max=spec["max"], step=spec.get("step"),
                value=value if value is not None else spec["min"],
                marks=[{"value": k, "label": str(v)} for k, v in marks.items()]
                      if marks else [],
                updatemode="mouseup",
                # No value bubble on hover/drag — the typed input shows it.
                # No fill bar either: it reads as min→value, meaningless here
                # (the old dcc slider used included=False for the same reason).
                showLabelOnHover=False,
                labelAlwaysOn=False,
                styles={"label": {"display": "none"},
                        "bar": {"display": "none"}},
                size="sm",
                color="#a07850",
                className="result-slider",
                mb=16,  # room for mark labels below the track
            ),
        ], className="result-control")

    if ctype == "number":
        return html.Div([
            html.Div([label, _reset_button(stage, name, manual)],
                     style={"display": "flex",
                            "justifyContent": "space-between",
                            "alignItems": "center"}),
            dmc.NumberInput(
                id={"type": "result-param", "stage": stage,
                    "param": name, "control": "input"},
                value=value,
                min=spec.get("min"), max=spec.get("max"),
                debounce=True,
                hideControls=False,
                size="xs",
            ),
        ], className="result-control")

    if ctype == "box":
        # A list-valued param (e.g. crop_box): one numeric input per element,
        # addressed as "<name>:<element index>" in the pattern-matching id.
        components = spec.get("components", [])
        values = value if isinstance(value, (list, tuple)) else [None] * len(components)
        inputs = []
        for j, comp_label in enumerate(components):
            inputs.append(html.Div([
                html.Div(comp_label, className="field-label"),
                dmc.NumberInput(
                    id={"type": "result-param", "stage": stage,
                        "param": f"{name}:{j}", "control": "input"},
                    value=values[j] if j < len(values) else None,
                    min=0,
                    debounce=True,
                    hideControls=False,
                    size="xs",
                ),
            ]))
        return html.Div([
            html.Div([label, _reset_button(stage, name, manual)],
                     style={"display": "flex",
                            "justifyContent": "space-between",
                            "alignItems": "center"}),
            html.Div(
                inputs,
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr",
                       "gap": "4px"},
            ),
        ], className="result-control")

    return html.Div()
