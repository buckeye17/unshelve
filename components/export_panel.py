"""Export modal component."""
from __future__ import annotations
from dash import html, dcc
import dash_mantine_components as dmc


def build_export_modal() -> dmc.Modal:
    return dmc.Modal(
        id="export-modal",
        title="Export",
        opened=False,
        size="lg",
        children=[
            dmc.Tabs(
                id="export-tabs",
                value="pdf",
                children=[
                    dmc.TabsList([
                        dmc.TabsTab("PDF",  value="pdf"),
                        dmc.TabsTab("Text", value="text"),
                        dmc.TabsTab("EPUB", value="epub"),
                    ]),

                    # ── PDF tab ───────────────────────────────────────────────
                    dmc.TabsPanel(value="pdf", children=[
                        html.Div([
                            # LoadingOverlay must be inside a positioned container
                            dmc.LoadingOverlay(id="export-pdf-overlay", visible=False,
                                               style={"position": "absolute", "zIndex": "10"}),
                            _field("Output path", dcc.Input(
                                id="pdf-output-path", type="text",
                                className="field-input",
                                placeholder="<auto — same dir as images>",
                                debounce=True,
                                style={"width": "100%"},
                            )),
                            _field("Page size", dcc.Dropdown(
                                id="pdf-page-size", className="field-select",
                                options=[{"label": v, "value": v}
                                         for v in ["A4", "Letter", "Custom"]],
                                value="A4",
                                clearable=False, searchable=False,
                            )),
                            _row([
                                _field("Margin top (mm)", dcc.Input(
                                    id="pdf-margin-top", type="number",
                                    className="field-input", value=10, style={"width": "100%"})),
                                _field("Margin bottom (mm)", dcc.Input(
                                    id="pdf-margin-bottom", type="number",
                                    className="field-input", value=10, style={"width": "100%"})),
                            ]),
                            _row([
                                _field("Margin left (mm)", dcc.Input(
                                    id="pdf-margin-left", type="number",
                                    className="field-input", value=10, style={"width": "100%"})),
                                _field("Margin right (mm)", dcc.Input(
                                    id="pdf-margin-right", type="number",
                                    className="field-input", value=10, style={"width": "100%"})),
                            ]),
                            _field("Colour mode", dcc.Dropdown(
                                id="pdf-colour-mode", className="field-select",
                                options=[{"label": v, "value": v}
                                         for v in ["Colour", "Greyscale", "Black & White"]],
                                value="Colour",
                                clearable=False, searchable=False,
                            )),
                            html.Div([
                                html.Div("JPEG quality", className="field-label"),
                                dcc.Slider(
                                    id="pdf-jpeg-quality",
                                    min=1, max=100, step=1, value=85,
                                    marks={1: "1", 50: "50", 100: "100"},
                                    tooltip={"placement": "bottom", "always_visible": True},
                                ),
                            ], className="param-row"),
                            _checklist("Include OCR text layer", "pdf-include-ocr", True),
                            html.Button("Export PDF", id="btn-export-pdf",
                                        className="btn btn-accent", n_clicks=0,
                                        style={"marginTop": "8px", "width": "100%"}),
                            html.Div("", id="export-pdf-status",
                                     style={"fontSize": "11px", "color": "var(--success)",
                                            "marginTop": "6px"}),
                        ], className="export-tab-body",
                           style={"position": "relative"}),
                    ]),

                    # ── Text tab ──────────────────────────────────────────────
                    dmc.TabsPanel(value="text", children=[
                        html.Div([
                            dmc.LoadingOverlay(id="export-text-overlay", visible=False,
                                               style={"position": "absolute", "zIndex": "10"}),
                            _field("Output directory", dcc.Input(
                                id="text-output-dir", type="text",
                                className="field-input",
                                placeholder="<same as images>",
                                debounce=True,
                                style={"width": "100%"},
                            )),
                            _field("Format", dcc.Dropdown(
                                id="text-format", className="field-select",
                                options=[{"label": v, "value": v}
                                         for v in ["Plain text", "Markdown", "HTML"]],
                                value="Plain text",
                                clearable=False, searchable=False,
                            )),
                            html.Button("Export Text", id="btn-export-text",
                                        className="btn btn-accent", n_clicks=0,
                                        style={"marginTop": "8px", "width": "100%"}),
                            html.Div("", id="export-text-status",
                                     style={"fontSize": "11px", "color": "var(--success)",
                                            "marginTop": "6px"}),
                        ], className="export-tab-body",
                           style={"position": "relative"}),
                    ]),

                    # ── EPUB tab ──────────────────────────────────────────────
                    dmc.TabsPanel(value="epub", children=[
                        html.Div([
                            dmc.LoadingOverlay(id="export-epub-overlay", visible=False,
                                               style={"position": "absolute", "zIndex": "10"}),
                            _field("Output path", dcc.Input(
                                id="epub-output-path", type="text",
                                className="field-input",
                                placeholder="<auto>",
                                debounce=True,
                                style={"width": "100%"},
                            )),
                            _field("Title", dcc.Input(
                                id="epub-title", type="text",
                                className="field-input", placeholder="Book title",
                                debounce=True, style={"width": "100%"})),
                            _field("Author", dcc.Input(
                                id="epub-author", type="text",
                                className="field-input", placeholder="Author name",
                                debounce=True, style={"width": "100%"})),
                            _row([
                                _field("Language", dcc.Input(
                                    id="epub-language", type="text",
                                    className="field-input", value="en",
                                    debounce=True, style={"width": "100%"})),
                                _field("ISBN (optional)", dcc.Input(
                                    id="epub-isbn", type="text",
                                    className="field-input", debounce=True,
                                    style={"width": "100%"})),
                            ]),
                            _field("Embed images", dcc.Dropdown(
                                id="epub-embed-images", className="field-select",
                                options=[{"label": v, "value": v}
                                         for v in ["None", "All pages as fallback"]],
                                value="None",
                                clearable=False, searchable=False,
                            )),
                            html.Button("Export EPUB", id="btn-export-epub",
                                        className="btn btn-accent", n_clicks=0,
                                        style={"marginTop": "8px", "width": "100%"}),
                            html.Div("", id="export-epub-status",
                                     style={"fontSize": "11px", "color": "var(--success)",
                                            "marginTop": "6px"}),
                        ], className="export-tab-body",
                           style={"position": "relative"}),
                    ]),
                ],
            ),
        ],
    )


# ── Helpers ────────────────────────────────────────────────────────────────────

def _field(label: str, control) -> html.Div:
    return html.Div([
        html.Div(label, className="field-label"),
        control,
    ], className="param-row")


def _row(children: list) -> html.Div:
    return html.Div(children, style={"display": "flex", "gap": "8px"})


def _checklist(label: str, id_: str, default: bool) -> dcc.Checklist:
    """Single-item checklist rendered as a labelled checkbox."""
    return dcc.Checklist(
        id=id_,
        options=[{"label": f" {label}", "value": "yes"}],
        value=["yes"] if default else [],
        style={"fontSize": "12px", "color": "var(--text)"},
        inputStyle={"accentColor": "var(--accent)", "marginRight": "4px"},
    )
