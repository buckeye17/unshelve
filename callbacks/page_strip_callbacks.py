"""Callback: render the page strip thumbnail list.

Design
------
``cb_render_page_strip`` is triggered by store changes only — never by the
500 ms poll interval.  While thumbnails are being generated (store-loading is
True) it returns a plain-text placeholder with no DMC components.  Once the
background thread finishes and store-loading flips to False, the callback fires
once more and builds the complete card list (including dmc.Menu portals) with
every thumbnail already on disk.

This "generate first, render once" approach avoids mounting/unmounting DMC
portal components on rapid interval ticks, which was the root cause of the
React TypeError crashes.
"""
from __future__ import annotations

from dash import callback, Output, Input, State
from dash.exceptions import PreventUpdate

_PROCESSING_PLACEHOLDER_ID = "strip-processing-placeholder"


# A blank verdict below this confidence means the classifier was not sure
# either way (0.7: ambiguous sharpness band, 0.6: no detector available) —
# worth a human look even when the verdict was "content".
_BLANK_CONFIDENT = 0.9

# At or below this the crop itself is in doubt: most of the ink was dropped
# (usually a cover), or a region was kept that may be a hand.
_CROP_DOUBTFUL = 0.45


def _review_reasons(page: dict) -> list[str]:
    """Why this page wants a human look (empty = it doesn't).

    Crop: the crop stage was not confident, and nobody set it by hand.

    Blankness: a blank suggestion awaiting acceptance, or an uncertain
    blank verdict.

    Order: page-number tracking exists to prove the scans are complete,
    unique and in order, so a page is flagged whenever that arithmetic
    could not confirm its position — "suspect" (the number sequence
    breaks around it: a missing, duplicated or misordered scan, or a
    stubborn misread) and "unknown" (nothing to verify against) both
    mean unconfirmed order. "verified" and "inferred" both prove it.
    No entry at all means the book pass has not run, which flags
    nothing.

    These are the signals that put the warning dot on the card; the
    reasons are shown on it verbatim."""
    reasons = []
    crop = (page.get("transforms") or {}).get("crop") or {}
    crop_conf = crop.get("confidence")
    if not page.get("is_blank", False) and not crop.get("manual_override") \
            and crop_conf is not None and crop_conf <= _CROP_DOUBTFUL:
        reasons.append("check crop")
    if not page.get("is_blank", False):
        conf = page.get("blank_confidence")
        if page.get("detected_blank"):
            reasons.append("possible blank")
        elif (page.get("detected_blank") is False
              and conf is not None and conf < _BLANK_CONFIDENT):
            reasons.append("uncertain blank")
    status = (page.get("page_number") or {}).get("status")
    if status == "suspect":
        reasons.append("breaks page order")
    elif status == "unknown":
        reasons.append("order unconfirmed")
    return reasons


def _blank_thumb_src(pages: list[dict]) -> str:
    """Small white data-URI thumbnail at the book page's aspect ratio, so
    an accepted blank shows in the strip as it will appear at export."""
    import numpy as np
    from pipeline.book.blank_pages import blank_canvas_size
    from store.cache import numpy_to_b64
    w, h = blank_canvas_size(pages)
    tw = max(1, round(80 * w / h))
    return numpy_to_b64(np.full((80, tw, 3), 255, dtype=np.uint8), fmt="PNG")


def _is_processing_placeholder(children) -> bool:
    """True when the strip currently shows the batch-run placeholder
    (children arrive serialised as component dicts)."""
    try:
        first = children[0] if isinstance(children, list) else children
        return (first or {}).get("props", {}).get("id") == _PROCESSING_PLACEHOLDER_ID
    except Exception:
        return False


@callback(
    Output("page-strip-scroll", "children"),
    Output("loading-page-strip", "display"),
    Input("store-project",         "data"),
    Input("store-ui",              "data"),
    Input("store-pipeline-status", "data"),
    Input("store-loading",         "data"),   # flips False→True→False on load
    Input("page-strip-filter",     "value"),
    State("page-strip-scroll",     "children"),
)
def cb_render_page_strip(project, ui, pipeline_status, loading, strip_filter,
                         current):
    from dash import html
    from components.page_strip import make_page_card

    pages = (project or {}).get("pages", [])
    if not pages:
        return [html.Div("No pages loaded.", style={
            "color": "var(--muted)", "fontSize": "11px", "padding": "10px"})], "auto"

    # While a batch run is active the blocking progress modal covers the app:
    # swap in a one-line placeholder ONCE, then freeze the strip entirely —
    # PreventUpdate on later ticks, with the dcc.Loading spinner forced
    # hidden so the in-flight poll requests cannot flash it either. When
    # running flips False, the status change renders the full list once.
    if (pipeline_status or {}).get("running"):
        if _is_processing_placeholder(current):
            raise PreventUpdate
        return [html.Div(
            f"⏳ Processing {len(pages)} pages…",
            id=_PROCESSING_PLACEHOLDER_ID,
            style={"color": "var(--muted)", "fontSize": "11px", "padding": "10px"},
        )], "hide"

    # While thumbnails are being generated show a lightweight placeholder.
    # No dmc.Menu / portal components are created here, so React has nothing
    # to mount/unmount on every poll tick.
    if loading:
        return [html.Div(
            f"⏳ Generating previews for {len(pages)} pages…",
            style={"color": "var(--muted)", "fontSize": "11px", "padding": "10px"},
        )], "auto"

    # store-loading just became False — all thumbnails are on disk.
    # Build the full card list exactly once.
    input_dir = project.get("input_dir")

    sel = (ui or {}).get("selected_page_index", 0)

    # One white thumbnail shared by every accepted blank (lazy: most books
    # have none at all).
    blank_src = None

    review_only = (strip_filter == "review")
    cards = []
    for i, page in enumerate(pages):
        reasons = _review_reasons(page)
        if review_only and not reasons:
            continue
        filename = page.get("filename", "")
        is_blank = page.get("is_blank", False)
        transforms = page.get("transforms", {})

        thumb_src = None
        if is_blank:
            if blank_src is None:
                blank_src = _blank_thumb_src(pages)
            thumb_src = blank_src
        elif input_dir:
            # No per-page exists()/stat() here: with 200+ pages on a network
            # drive those calls stall every re-render (this fires on each
            # poll tick during a batch). Thumbnails were ensured before
            # store-loading flipped False; the cache-buster changes whenever
            # the page's transforms change, i.e. whenever the thumbnail is
            # regenerated from a new processed result.
            v = abs(hash(str(transforms))) % 1_000_000
            thumb_src = f"/thumb/{filename}?v={v}"
        detected_blank = bool(page.get("detected_blank")) and not is_blank
        if is_blank:
            # Nothing left to do on an accepted blank: it exports as the
            # white canvas the thumbnail shows.
            status = "done"
        elif transforms:
            status = "done"
        else:
            status = "pending"

        # The detected (or inferred, in parens) printed page number joins
        # the footer; any review reason puts the warning dot on the card.
        pn = page.get("page_number") or {}
        pn_label = None
        if pn.get("number") is not None:
            from pipeline.book.page_numbers import int_to_roman
            num_txt = int_to_roman(pn["number"]) if pn.get("kind") == "roman" \
                else str(pn["number"])
            pn_label = f"({num_txt})" if pn.get("status") == "inferred" \
                else f"#{num_txt}"
        if reasons and status == "done":
            status = "warning"

        cards.append(make_page_card(
            page_index=page.get("index", i),
            page_num=i + 1,
            thumb_src=thumb_src,
            status=status,
            selected=(i == sel),
            page_number_label=pn_label,
            blank_label="blank" if is_blank else ("blank?" if detected_blank else None),
            review_reasons=reasons,
        ))

    if review_only and not cards:
        return [html.Div("No pages need review.", style={
            "color": "var(--muted)", "fontSize": "11px",
            "padding": "10px"})], "auto"
    return cards, "auto"
