"""Pipeline progress modal component."""
from __future__ import annotations
import dash_mantine_components as dmc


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
            dmc.Text("", id="pipeline-progress-label", size="sm", mb=8),
            dmc.Progress(
                id="pipeline-progress-bar",
                value=0,
                size="xl",
                striped=True,
                animated=True,
            ),
            dmc.Text("", id="pipeline-progress-errors", size="xs", c="red", mt=8),
        ],
    )
