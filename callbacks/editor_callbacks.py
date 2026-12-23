"""Callbacks: editor rendering and view mode."""
from __future__ import annotations
from pathlib import Path

import plotly.graph_objects as go
from dash import callback, Output, Input, State, Patch, ctx, html, no_update
from dash.exceptions import PreventUpdate

from callbacks.busy import BLOCK_CLICKS


# ── Figure builder ─────────────────────────────────────────────────────────────

_BG      = "#0c0a07"   # --bg
_MUTED   = "#8a7d68"   # --muted
_BORDER  = "#332e20"   # --border
_ACCENT  = "#a07850"   # --accent
_FONT    = "Special Elite, Georgia, serif"

_GRAPH_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "modeBarButtonsToRemove": ["toImage", "sendDataToCloud"],
    "displaylogo": False,
}
# Manual crop mode adds the shape-drawing tools to the modebar so the user
# can switch between drawing a fresh box and panning.
_GRAPH_CONFIG_DRAW = {**_GRAPH_CONFIG,
                      "modeBarButtonsToAdd": ["drawrect", "eraseshape"]}


def _build_figure(img_src: str | None, placeholder: str = "No preview",
                  crop_box: list | None = None,
                  manual_crop: bool = False,
                  uirevision: str | None = None) -> go.Figure:
    """Wrap a base64 image in a Plotly figure, or show placeholder text.

    *manual_crop* turns the figure into a crop editor: dragmode is
    "drawrect", *crop_box* ([left, top, right, bottom] in image pixels) is
    overlaid as an editable rectangle, and layout.meta records the image
    size so cb_manual_crop_draw can map shape coordinates back to pixels.
    """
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

    if manual_crop:
        if crop_box:
            left, top, right, bottom = (float(v) for v in crop_box)
            fig.add_shape(
                type="rect",
                x0=left, x1=right,
                y0=h - bottom, y1=h - top,   # figure y runs bottom-up
                line=dict(color=_ACCENT, width=2),
                fillcolor="rgba(160, 120, 80, 0.10)",
                editable=True,
            )
        fig.update_layout(
            dragmode="drawrect",
            newshape=dict(line=dict(color=_ACCENT, width=2),
                          fillcolor="rgba(160, 120, 80, 0.10)"),
            meta={"manual_crop": True, "img_w": w, "img_h": h},
            # Keep the user's zoom/pan while they tweak the box — the
            # underlying (pre-crop) image doesn't change between tweaks.
            uirevision=uirevision,
        )
    return fig


# ── Render editor (rendering callback — no prevent_initial_call) ───────────────

@callback(
    Output("editor-graph",        "figure"),
    Output("editor-graph",        "config"),
    Output("page-counter",        "children"),
    Output("step-through-badge",  "children"),
    Output("step-through-badge",  "style"),
    Output("btn-view-raw",        "className"),
    Output("btn-view-processed",  "className"),
    Output("btn-view-diff",       "className"),
    Input("store-ui",             "data"),
    Input("store-project",        "data"),
    Input("store-step-through",   "data"),
    Input("store-accordion",      "data"),
    Input("store-pipeline-status","data"),
)
def cb_render_editor(ui, project, step_through, accordion_state, pipeline_status):
    # A batch run patches store-project on every 500 ms poll tick; re-encoding
    # the page image behind the blocking progress modal is wasted work. When
    # running flips False this Input fires once more for the final render.
    if (pipeline_status or {}).get("running"):
        from dash.exceptions import PreventUpdate
        raise PreventUpdate

    pages = (project or {}).get("pages", [])
    if not pages:
        return (
            _build_figure(None, "Open a project to begin."),
            _GRAPH_CONFIG,
            "— / —",
            "", {"display": "none"},
            "btn btn-sm", "btn btn-sm active", "btn btn-sm",
        )

    sel = (ui or {}).get("selected_page_index", 0)
    sel = max(0, min(sel, len(pages) - 1))
    page = pages[sel]
    view_mode = (ui or {}).get("view_mode", "processed")

    # Step-through overrides view mode
    from callbacks.pipeline_callbacks import step_state
    step      = step_state(step_through, sel)
    st_active = step["active"]
    st_idx    = step["completed_stage_index"]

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

    # Manual crop editing: the Crop section is expanded with the Manual Crop
    # tool selected — show the crop stage's INPUT image with the current box
    # as an editable rectangle (what's inside the box is what gets kept).
    manual_crop = (not st_active and view_mode == "processed"
                   and not page.get("is_blank")
                   and _manual_crop_expanded(project, accordion_state, page))
    crop_box = None
    if manual_crop:
        entry = (page.get("transforms") or {}).get("crop") or {}
        crop_box = (entry.get("params") or {}).get("crop_box")
        img_src = _crop_input_src(project, page)
        badge_text  = "Manual crop — drag a box on the image"
        badge_style = {"display": "inline-block"}
    else:
        expanded = None if st_active else \
            (accordion_state or {}).get("expanded")
        img_src = _get_image_src(project, page, view_mode, expanded)
        if expanded is not None and view_mode == "processed" \
                and not page.get("is_blank"):
            from config import STAGE_DISPLAY_NAMES
            stage = _last_enabled_stage(project, expanded)
            badge_text  = (f"Preview: after {STAGE_DISPLAY_NAMES[stage]}"
                           if stage else "Preview: raw")
            badge_style = {"display": "inline-block"}

    placeholder = f"No preview for p.{sel + 1}"
    figure = _build_figure(img_src, placeholder,
                           crop_box=crop_box, manual_crop=manual_crop,
                           uirevision=f"manual-crop:{sel}")
    config = _GRAPH_CONFIG_DRAW if manual_crop else _GRAPH_CONFIG

    counter = f"{sel + 1} / {len(pages)}"

    # Toggle button active states
    btn_raw  = "btn btn-sm" + (" active" if view_mode == "raw"       else "")
    btn_proc = "btn btn-sm" + (" active" if view_mode == "processed" else "")
    btn_diff = "btn btn-sm" + (" active" if view_mode == "diff"      else "")

    return (figure, config, counter, badge_text, badge_style,
            btn_raw, btn_proc, btn_diff)


def _manual_crop_expanded(project: dict, accordion_state: dict | None,
                          page: dict) -> bool:
    """True when the expanded accordion section is the crop stage and the
    page's tool for it is manual_crop (and the stage is enabled)."""
    from pipeline.registry import page_tool
    expanded = (accordion_state or {}).get("expanded")
    if expanded is None:
        return False
    configs = (project or {}).get("stage_configs", [])
    if not (0 <= expanded < len(configs)):
        return False
    cfg = configs[expanded]
    return (cfg.get("stage") == "crop"
            and page_tool(cfg, (page.get("transforms") or {}).get("crop"))
            == "manual_crop"
            and cfg.get("enabled", True))


def _crop_input_src(project: dict, page: dict) -> str | None:
    """Image the crop stage receives: the cached output of the last enabled
    image-altering stage before crop, falling back to the raw scan."""
    if not project.get("input_dir"):
        return None
    configs = project.get("stage_configs", [])
    crop_idx = next((i for i, c in enumerate(configs)
                     if c["stage"] == "crop"), len(configs))
    stage = _last_enabled_stage(project, crop_idx - 1)
    path = _stage_image_path(project, page, stage) if stage else None
    if path:
        from store.cache import path_to_b64
        return path_to_b64(path)
    return _get_image_src(project, page, "raw")


def _last_enabled_stage(project: dict, upto: int | None = None) -> str | None:
    """The last image-altering stage that is on, looking no further than
    stage index *upto*."""
    configs = project.get("stage_configs", [])
    if upto is not None:
        configs = configs[:upto + 1]
    enabled = [c["stage"] for c in configs
               if c.get("enabled", True) and c["stage"] != "ocr"]
    return enabled[-1] if enabled else None


def _stage_image_path(project: dict, page: dict, stage: str) -> Path | None:
    from pipeline.runner import ensure_stage_image
    try:
        return ensure_stage_image(
            Path(project["input_dir"]), page.get("filename", ""),
            project.get("stage_configs", []), page.get("transforms"), stage)
    except Exception:
        return None


def _effective_processed_path(project: dict, cache, page: dict,
                              expanded: int | None = None) -> Path | None:
    """Path of the image the "processed" view shows.

    While a pipeline section is open (*expanded*) the preview stops at that
    stage, so its settings can be judged on their own; otherwise it is the
    finished page. None when no image-altering stage is on (raw view)."""
    stage = _last_enabled_stage(project, expanded)
    if stage is None:
        return None
    if expanded is not None and stage != _last_enabled_stage(project):
        path = _stage_image_path(project, page, stage)
        if path:
            return path
    return cache.processed_path(page.get("filename", ""))


def _get_image_src(project: dict, page: dict, view_mode: str,
                   expanded: int | None = None) -> str | None:
    if not project.get("input_dir"):
        return None
    from store.cache import ImageCache, load_image, numpy_to_b64
    from config import images_dir
    input_dir = Path(project["input_dir"])
    img_dir = images_dir(input_dir)
    cache = ImageCache(input_dir / ".unshelve")
    filename = page.get("filename", "")

    if page.get("is_blank") and view_mode != "raw":
        # An accepted blank exports as a clean white canvas at the book's
        # final page size; every processed view portrays exactly that.
        # The raw view keeps showing the scan so the flag can be verified.
        from pipeline.book.blank_pages import blank_canvas
        return numpy_to_b64(blank_canvas(project.get("pages", [])))

    if view_mode == "raw":
        raw = img_dir / filename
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
        path = _effective_processed_path(project, cache, page, expanded)
        src = path_to_b64(path) if path else None
        if src:
            return src
        # Fall back to raw
        raw = img_dir / filename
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
        path  = _effective_processed_path(project, cache, page, expanded)
        proc  = cache.load_image(path) if path else None
        raw_p = img_dir / filename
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


# ── Manual crop: drawn/dragged rectangle → crop box ────────────────────────────

_SHAPE_COORD_KEYS = ("x0", "x1", "y0", "y1")


def _shape_to_box(relayout: dict, figure: dict) -> list[int] | None:
    """Extract [left, top, right, bottom] image pixels from a shape relayout.

    Handles both event forms: a full "shapes" list (new rectangle drawn or
    erased) and per-coordinate "shapes[i].x0" keys (existing rectangle
    dragged/resized). Returns None for non-shape relayouts (zoom/pan) or
    when the figure is not in manual crop mode.
    """
    layout = (figure or {}).get("layout") or {}
    meta = layout.get("meta")
    if not (isinstance(meta, dict) and meta.get("manual_crop")):
        return None
    w, h = meta.get("img_w"), meta.get("img_h")
    if not w or not h:
        return None

    if "shapes" in relayout:
        shapes = relayout["shapes"] or []
        if not shapes:
            # Box erased via the modebar → keep the whole image
            return [0, 0, int(w), int(h)]
        coords = {k: shapes[-1].get(k) for k in _SHAPE_COORD_KEYS}
    else:
        edits = {k: v for k, v in relayout.items()
                 if k.startswith("shapes[")
                 and k.rsplit(".", 1)[-1] in _SHAPE_COORD_KEYS}
        if not edits:
            return None
        idx = int(next(iter(edits)).split("[", 1)[1].split("]", 1)[0])
        existing = layout.get("shapes") or []
        base = existing[idx] if idx < len(existing) else {}
        coords = {k: base.get(k) for k in _SHAPE_COORD_KEYS}
        for k, v in edits.items():
            coords[k.rsplit(".", 1)[-1]] = v

    if any(coords.get(k) is None for k in _SHAPE_COORD_KEYS):
        return None
    left   = min(coords["x0"], coords["x1"])
    right  = max(coords["x0"], coords["x1"])
    top    = h - max(coords["y0"], coords["y1"])   # figure y runs bottom-up
    bottom = h - min(coords["y0"], coords["y1"])
    box = [
        max(0, min(int(w), round(left))),
        max(0, min(int(h), round(top))),
        max(0, min(int(w), round(right))),
        max(0, min(int(h), round(bottom))),
    ]
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None
    return box


@callback(
    Output("store-project", "data",     allow_duplicate=True),
    Output("notify-area",   "children", allow_duplicate=True),
    Input("editor-graph",  "relayoutData"),
    State("editor-graph",  "figure"),
    State("store-project", "data"),
    State("store-ui",      "data"),
    prevent_initial_call=True,
    running=BLOCK_CLICKS,
)
def cb_manual_crop_draw(relayout, figure, project, ui):
    """A rectangle drawn or dragged on the editor while Manual Crop is being
    edited becomes the page's crop box (a per-page manual override, same
    path as editing the Left/Top/Right/Bottom inputs)."""
    if not relayout or not project or not project.get("pages") \
            or not project.get("input_dir"):
        raise PreventUpdate
    box = _shape_to_box(relayout, figure)
    if box is None:
        raise PreventUpdate

    sel = (ui or {}).get("selected_page_index", 0)
    pages = project["pages"]
    if not (0 <= sel < len(pages)):
        raise PreventUpdate
    page = pages[sel]
    if page.get("is_blank"):
        raise PreventUpdate

    stored = (((page.get("transforms") or {}).get("crop") or {})
              .get("params") or {}).get("crop_box")
    if stored is not None and [int(round(v)) for v in stored] == box:
        raise PreventUpdate   # re-render echo, not a user change

    from pipeline.runner import reapply_page_with_override
    from callbacks.project_callbacks import _toast
    try:
        new_transforms = reapply_page_with_override(
            Path(project["input_dir"]), page["filename"],
            project.get("stage_configs", []),
            page.get("transforms") or {},
            "crop", {"crop_box": box},
        )
    except Exception as exc:
        return no_update, _toast(f"Manual crop failed: {exc}", "error")

    p = Patch()
    p["pages"][sel]["transforms"] = new_transforms
    from callbacks.pipeline_callbacks import _refresh_page_numbers
    _refresh_page_numbers(p, project)
    return p, no_update
