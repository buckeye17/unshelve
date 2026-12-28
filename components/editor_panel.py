"""Editor / preview panel — centre column."""
from __future__ import annotations
from dash import html, dcc


def build_editor_layout() -> html.Div:
    """Static shell for the editor panel.  Dynamic content updated by callbacks."""
    return html.Div([
        # ── Toolbar ──────────────────────────────────────────────────────────
        html.Div([
            # View toggle
            html.Div([
                html.Button("Raw",       id="btn-view-raw",       className="btn btn-sm",        n_clicks=0),
                html.Button("Processed", id="btn-view-processed", className="btn btn-sm active", n_clicks=0),
                html.Button("Diff",      id="btn-view-diff",      className="btn btn-sm",        n_clicks=0),
            ], className="toggle-group"),

            # Step-through badge (hidden when not in step-through mode)
            html.Span("", id="step-through-badge", className="view-badge",
                      style={"display": "none"}),

            html.Div(style={"flex": "1"}),

            # Blank-page controls: per-page manual flag toggle, and a bulk
            # accept for the book pass's detected blanks (shown only when
            # unaccepted detections exist).
            html.Button("Accept blanks", id="btn-accept-blanks",
                        className="btn btn-sm", n_clicks=0,
                        style={"display": "none"}),
            html.Button("", id="btn-reviewed",
                        className="btn btn-sm", n_clicks=0,
                        style={"display": "none"},
                        title="This page is fine: take it out of the Review "
                              "list (click again to put it back)"),
            html.Button("◻ Blank", id="btn-toggle-blank",
                        className="btn btn-sm", n_clicks=0,
                        title="Mark/unmark this page as a blank page "
                              "(blank pages are skipped by processing and "
                              "exported as clean empty pages)"),
            html.Button("Leave out", id="btn-leave-out",
                        className="btn btn-sm", n_clicks=0,
                        title="Leave this page out of the book, such as the "
                              "second scan of the same page (click again to "
                              "take it back in). The scan is kept."),
        ], className="editor-toolbar"),

        # What somebody raised about this page, with the answers to choose
        # from (callbacks/issue_callbacks.py)
        html.Div(id="issue-panel", className="issue-panel", children=[]),

        # ── Image area (Plotly figure — native zoom/pan via modebar) ─────────
        dcc.Loading(
            id="loading-editor",
            type="circle",
            color="#a07850",
            # parent_style is applied to the outer wrapper div AND the content
            # wrapper div by Dash 4's Loading component (style= only goes to
            # the spinner itself, which is the wrong target).
            parent_style={
                "flex": "1",
                "minHeight": "0",
                "display": "flex",
                "flexDirection": "column",
            },
            children=dcc.Graph(
                id="editor-graph",
                responsive=True,
                config={
                    "scrollZoom": True,
                    "displayModeBar": True,
                    "modeBarButtonsToRemove": ["toImage", "sendDataToCloud"],
                    "displaylogo": False,
                },
                style={"flex": "1", "minHeight": "0"},
            ),
        ),

        # ── Footer ────────────────────────────────────────────────────────────
        html.Div([
            html.Button("◄ Prev",   id="btn-prev", className="btn btn-sm", n_clicks=0),
            html.Span("— / —",      id="page-counter", className="page-counter"),
            html.Button("Next ►",   id="btn-next", className="btn btn-sm", n_clicks=0),
            html.Div(style={"flex": "1"}),
            html.Button("↺ Reset page",  id="btn-reset-page",  className="btn btn-sm", n_clicks=0),
            html.Button("⇉ Apply all",   id="btn-apply-all",   className="btn btn-sm btn-accent", n_clicks=0),
        ], className="editor-footer"),
    ], className="editor-outer")
