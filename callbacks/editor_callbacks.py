"""Callbacks: editor rendering and view mode."""
from __future__ import annotations
from pathlib import Path

import plotly.graph_objects as go
from dash import callback, Output, Input, State, Patch, ctx, html, no_update
from dash.exceptions import PreventUpdate


# ── Figure builder ─────────────────────────────────────────────────────────────

_BG      = "#0c0a07"   # --bg
_MUTED   = "#8a7d68"   # --muted
_BORDER  = "#332e20"   # --border
_FONT    = "Special Elite, Georgia, serif"


def _build_figure(img_src: str | None, placeholder: str = "No preview") -> go.Figure:
    """Wrap a base64 image in a Plotly figure, or show placeholder text."""
    fig = go.Figure()

    if img_src is None:
        fig.add_annotation(
            text=placeholder,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(color=_MUTED, size=14, family=_FONT),
        )
        fig.update_layout(
            paper_bgcolor=_BG,
            plot_bgcolor=_BG,
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(visible=False, fixedrange=True),
            yaxis=dict(visible=False, fixedrange=True),
        )
        return fig

    # Decode just enough to read the image dimensions.
    try:
        import base64, io
        from PIL import Image as PILImage
        b64 = img_src.split(",", 1)[1]
        pil = PILImage.open(io.BytesIO(base64.b64decode(b64)))
        w, h = pil.size
    except Exception:
        w, h = 800, 1100   # safe fallback

    # Place the image as a layout image anchored to data coordinates.
    fig.add_layout_image(
        source=img_src,
        x=0, y=h,           # top-left corner in data coords
        xref="x", yref="y",
        sizex=w, sizey=h,
        sizing="stretch",
        layer="below",
    )
    # Invisible scatter sets the axis extents (prevents Plotly from
    # defaulting to [0, 1] when there are no data traces).
    fig.add_trace(go.Scatter(
        x=[0, w], y=[0, h],
        mode="markers",
        marker=dict(opacity=0, size=0),
        hoverinfo="none",
        showlegend=False,
    ))
    fig.update_xaxes(
        range=[0, w],
        showticklabels=False, showgrid=False, zeroline=False,
        fixedrange=False,
    )
    fig.update_yaxes(
        range=[0, h],
        showticklabels=False, showgrid=False, zeroline=False,
        scaleanchor="x", scaleratio=1,
        fixedrange=False,
    )
    fig.update_layout(
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        margin=dict(l=0, r=0, t=0, b=0),
        dragmode="pan",
    )
    return fig


# ── Render editor (rendering callback — no prevent_initial_call) ───────────────

@callback(
    Output("editor-graph",        "figure"),
    Output("page-counter",        "children"),
    Output("step-through-badge",  "children"),
    Output("step-through-badge",  "style"),
    Output("btn-view-raw",        "className"),
    Output("btn-view-processed",  "className"),
    Output("btn-view-diff",       "className"),
    Input("store-ui",             "data"),
    Input("store-project",        "data"),
    Input("store-step-through",   "data"),
)
def cb_render_editor(ui, project, step_through):
    pages = (project or {}).get("pages", [])
    if not pages:
        return (
            _build_figure(None, "Open a project to begin."),
            "— / —",
            "", {"display": "none"},
            "btn btn-sm", "btn btn-sm active", "btn btn-sm",
        )

    sel = (ui or {}).get("selected_page_index", 0)
    sel = max(0, min(sel, len(pages) - 1))
    page = pages[sel]
    view_mode = (ui or {}).get("view_mode", "processed")

    # Step-through overrides view mode
    st_active = (step_through or {}).get("active", False)
    st_idx    = (step_through or {}).get("completed_stage_index", -1)

    badge_text  = ""
    badge_style = {"display": "none"}
    if st_active and st_idx >= 0:
        stage_configs = project.get("stage_configs", [])
        enabled = [c for c in stage_configs if c.get("enabled", True)]
        if st_idx < len(enabled):
            stage_name  = enabled[st_idx]["stage"]
            badge_text  = f"After: {stage_name}"
            badge_style = {"display": "inline-block"}
            view_mode   = f"stage:{stage_name}"
    elif st_active and st_idx == -1:
        view_mode   = "raw"
        badge_text  = "Viewing: raw"
        badge_style = {"display": "inline-block"}

    img_src = _get_image_src(project, page, view_mode)
    placeholder = f"No preview for p.{sel + 1}"
    figure = _build_figure(img_src, placeholder)

    counter = f"{sel + 1} / {len(pages)}"

    # Toggle button active states
    btn_raw  = "btn btn-sm" + (" active" if view_mode == "raw"       else "")
    btn_proc = "btn btn-sm" + (" active" if view_mode == "processed" else "")
    btn_diff = "btn btn-sm" + (" active" if view_mode == "diff"      else "")

    return (figure, counter, badge_text, badge_style, btn_raw, btn_proc, btn_diff)


def _effective_processed_path(project: dict, cache, filename: str) -> Path | None:
    """Path of the preview image honouring the currently enabled stages.

    Expanding an accordion section temporarily disables the stages below it,
    so the preview must show the cached output of the *last enabled*
    image-altering stage, not the final processed image.  Falls back to the
    processed image when that per-stage cache doesn't exist (older caches);
    returns None when no image-altering stage is enabled (raw view)."""
    stage_configs = project.get("stage_configs", [])
    enabled = [c["stage"] for c in stage_configs
               if c.get("enabled", True) and c["stage"] != "ocr"]
    if not enabled:
        return None
    stage_p = cache.stage_path(filename, enabled[-1])
    if stage_p.exists():
        return stage_p
    return cache.processed_path(filename)


def _get_image_src(project: dict, page: dict, view_mode: str) -> str | None:
    if not project.get("input_dir"):
        return None
    from store.cache import ImageCache, load_image, numpy_to_b64
    input_dir = Path(project["input_dir"])
    cache = ImageCache(input_dir / ".unshelve")
    filename = page.get("filename", "")

    if page.get("is_blank"):
        return None

    if view_mode == "raw":
        raw = input_dir / filename
        if raw.exists():
            import base64
            data = raw.read_bytes()
            ext  = raw.suffix.lower().lstrip(".")
            mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
                    "png": "image/png", "tiff": "image/tiff"}.get(ext, "image/jpeg")
            enc  = base64.b64encode(data).decode()
            return f"data:{mime};base64,{enc}"
        return None

    elif view_mode == "processed":
        from store.cache import path_to_b64
        path = _effective_processed_path(project, cache, filename)
        src = path_to_b64(path) if path else None
        if src:
            return src
        # Fall back to raw
        raw = input_dir / filename
        if raw.exists():
            import base64
            enc = base64.b64encode(raw.read_bytes()).decode()
            return f"data:image/jpeg;base64,{enc}"
        return None

    elif view_mode.startswith("stage:"):
        stage_name = view_mode.split(":", 1)[1]
        src = cache.stage_b64(filename, stage_name)
        if src:
            return src
        return _get_image_src(project, page, "processed")

    elif view_mode == "diff":
        path  = _effective_processed_path(project, cache, filename)
        proc  = cache.load_image(path) if path else None
        raw_p = input_dir / filename
        if proc is not None and raw_p.exists():
            raw_img = load_image(raw_p)
            import cv2, numpy as np
            if raw_img.shape != proc.shape:
                raw_img = cv2.resize(raw_img, (proc.shape[1], proc.shape[0]))
            diff       = cv2.absdiff(raw_img, proc)
            diff_boost = np.clip(diff * 5, 0, 255).astype("uint8")
            return numpy_to_b64(diff_boost)
        return None

    return None


# ── Set view mode ──────────────────────────────────────────────────────────────

@callback(
    Output("store-ui", "data", allow_duplicate=True),
    Input("btn-view-raw",       "n_clicks"),
    Input("btn-view-processed", "n_clicks"),
    Input("btn-view-diff",      "n_clicks"),
    prevent_initial_call=True,
)
def cb_set_view_mode(raw, proc, diff):
    trigger  = ctx.triggered_id
    mode_map = {
        "btn-view-raw":       "raw",
        "btn-view-processed": "processed",
        "btn-view-diff":      "diff",
    }
    p = Patch()
    p["view_mode"] = mode_map.get(trigger, "processed")
    return p
