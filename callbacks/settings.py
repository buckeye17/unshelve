"""Callbacks: the settings, kept as they are changed."""
from __future__ import annotations

from dash import ALL, Input, Output, callback, ctx, no_update
from dash.exceptions import PreventUpdate

from agent import costs, preferences
from callbacks.acting import EXPECTED, notice


@callback(
    Output("notice", "children", allow_duplicate=True),
    Output("custom-size", "hidden"),
    Input({"type": "file-value", "kind": ALL, "name": ALL}, "value"),
    Input({"type": "file-check", "kind": ALL, "name": ALL}, "checked"),
    prevent_initial_call=True,
)
def cb_file(_values, _checked):
    changed = [(ctx.triggered_id, entry["value"]) for entry in ctx.triggered] \
        if ctx.triggered_id else []
    # More than one at a time: the screen was put up
    if len(changed) != 1:
        raise PreventUpdate
    where, value = changed[0]
    kind, name = where["kind"], where["name"]
    if preferences.files(kind)[name] == value:
        raise PreventUpdate
    try:
        preferences.set_file(kind, name, value)
    except EXPECTED as exc:
        return notice(f"Not kept: {exc}", wrong=True), no_update
    return notice("Kept."), \
        value != "Custom" if name == "page_size" else no_update


@callback(
    Output("notice", "children", allow_duplicate=True),
    Input("month-limit", "value"),
    prevent_initial_call=True,
)
def cb_month_limit(value):
    limit = None if value in (None, "") else float(value)
    if limit == costs.month_limit():    # it was only shown
        raise PreventUpdate
    costs.set_month_limit(limit)
    return notice("There is no limit now." if limit is None else
                  f"The limit is ${limit:.2f} a month, from the next book on.")
