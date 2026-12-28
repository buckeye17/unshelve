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
                            _field("Page size", dmc.Select(
                                id="pdf-page-size", size="xs",
                                data=[{"label": "Same as the book",
                                       "value": "Detected"},
                                      *({"label": v, "value": v}
                                        for v in ("A4", "Letter", "Custom"))],
                                value="Detected",
                                allowDeselect=False,
                            )),
                            html.Div([
                                _millimetres("Width (mm)", "pdf-custom-width",
                                             210, least=1),
                                _millimetres("Height (mm)", "pdf-custom-height",
                                             297, least=1),
                            ], id="pdf-custom-size", style={"display": "none"}),
                            # The processed pages already have margins of
                            # their own; these are added around them.
                            _row([
                                _millimetres("Extra margin top (mm)",
                                             "pdf-margin-top", 0),
                                _millimetres("Extra margin bottom (mm)",
                                             "pdf-margin-bottom", 0),
                            ]),
                            _row([
                                _millimetres("Extra margin left (mm)",
                                             "pdf-margin-left", 0),
                                _millimetres("Extra margin right (mm)",
                                             "pdf-margin-right", 0),
                            ]),
                            _field("Colour mode", dmc.Select(
                                id="pdf-colour-mode", size="xs",
                                data=["Colour", "Greyscale", "Black & White"],
                                value="Colour",
                                allowDeselect=False,
                            )),
                            html.Div([
                                html.Div("JPEG quality (colour and grey pages)", className="field-label"),
                                dmc.Slider(
                                    id="pdf-jpeg-quality",
                                    min=1, max=100, step=1, value=85,
                                    marks=[{"value": v, "label": str(v)}
                                           for v in (1, 50, 85, 100)],
                                    labelAlwaysOn=True, color="#a07850", size="sm",
                                    mt=26, mb=22,
                                ),
                            ], className="param-row"),
                            dmc.Checkbox(
                                id="pdf-include-ocr", checked=True, size="xs",
                                label="Include OCR text layer"),
                            html.Button("Export PDF", id="btn-export-pdf",
                                        className="btn btn-accent", n_clicks=0,
                                        style={"marginTop": "8px", "width": "100%"}),
                            html.Div("", id="export-pdf-status",
                                     style={"fontSize": "11px", "color": "var(--success)",
                                            "overflowWrap": "anywhere",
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
                            _field("Format", dmc.Select(
                                id="text-format", size="xs",
                                data=["Plain text", "Markdown", "HTML"],
                                value="Plain text",
                                allowDeselect=False,
                            )),
                            html.Button("Export Text", id="btn-export-text",
                                        className="btn btn-accent", n_clicks=0,
                                        style={"marginTop": "8px", "width": "100%"}),
                            html.Div("", id="export-text-status",
                                     style={"fontSize": "11px", "color": "var(--success)",
                                            "overflowWrap": "anywhere",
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
                                className="field-input",
                                placeholder="<name of the folder>",
                                debounce=True, style={"width": "100%"})),
                            _field("Author", dcc.Input(
                                id="epub-author", type="text",
                                className="field-input", placeholder="Author name",
                                debounce=True, style={"width": "100%"})),
                            _row([
                                _field("Language", dcc.Input(
                                    id="epub-language", type="text",
                                    className="field-input",
                                    placeholder="en",
                                    debounce=True, style={"width": "100%"})),
                                _field("ISBN (optional)", dcc.Input(
                                    id="epub-isbn", type="text",
                                    className="field-input", debounce=True,
                                    style={"width": "100%"})),
                            ]),
                            _field("Embed images", dmc.Select(
                                id="epub-embed-images", size="xs",
                                data=[{"label": "Pictures and tables",
                                       "value": "Pictures"},
                                      {"label": "None", "value": "None"},
                                      {"label": "An image of every page",
                                       "value": "All pages as fallback"}],
                                value="Pictures",
                                allowDeselect=False,
                            )),
                            html.Button("Export EPUB", id="btn-export-epub",
                                        className="btn btn-accent", n_clicks=0,
                                        style={"marginTop": "8px", "width": "100%"}),
                            html.Div("", id="export-epub-status",
                                     style={"fontSize": "11px", "color": "var(--success)",
                                            "overflowWrap": "anywhere",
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


def _millimetres(label: str, id_: str, value: float, least: float = 0) -> html.Div:
    return html.Div(_field(label, dmc.NumberInput(
        id=id_, value=value, min=least, max=2000, decimalScale=1, size="xs",
    )), style={"flex": "1"})


def _row(children: list) -> html.Div:
    return html.Div(children, style={"display": "flex", "gap": "8px"})

