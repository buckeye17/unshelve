"""Pipeline progress modal component."""
from __future__ import annotations
import dash_mantine_components as dmc
from dash import html


def build_progress_modal() -> dmc.Modal:
    """Blocking modal shown while a batch pipeline run is in progress.

    Opened/closed and updated by cb_render_progress_modal (poll_callbacks);
    it has no close button because it dismisses itself when the run ends.
    """
    return dmc.Modal(
        id="pipeline-progress-modal",
        title="Processing pages",
        opened=False,
        centered=True,
        size="md",
        withCloseButton=False,
        closeOnClickOutside=False,
        closeOnEscape=False,
        children=[
            dmc.Text("", id="pipeline-progress-label", size="sm",
                     mt=12, mb=8),
            # One row per pipeline stage (plus page-number verification),
            # built by cb_render_progress_modal.
            html.Div(id="pipeline-progress-bars"),
            dmc.Text("", id="pipeline-progress-errors", size="xs", c="red", mt=8),
            html.Div(html.Button("Stop", id="btn-cancel-run",
                                 className="btn", n_clicks=0),
                     style={"display": "flex", "justifyContent": "flex-end",
                            "marginTop": "12px"}),
        ],
    )
