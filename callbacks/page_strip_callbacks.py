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

from dash import callback, Output, Input
from dash.exceptions import PreventUpdate


@callback(
    Output("page-strip-scroll", "children"),
    Input("store-project",         "data"),
    Input("store-ui",              "data"),
    Input("store-pipeline-status", "data"),
    Input("store-loading",         "data"),   # flips False→True→False on load
)
def cb_render_page_strip(project, ui, pipeline_status, loading):
    from dash import html
    from components.page_strip import make_page_card

    pages = (project or {}).get("pages", [])
    if not pages:
        return [html.Div("No pages loaded.", style={
            "color": "var(--muted)", "fontSize": "11px", "padding": "10px"})]

    # While thumbnails are being generated show a lightweight placeholder.
    # No dmc.Menu / portal components are created here, so React has nothing
    # to mount/unmount on every poll tick.
    if loading:
        return [html.Div(
            f"⏳ Generating previews for {len(pages)} pages…",
            style={"color": "var(--muted)", "fontSize": "11px", "padding": "10px"},
        )]

    # Same while a batch run is active: the blocking progress modal covers
    # the app, and rebuilding hundreds of cards on every poll tick is wasted
    # work. When running flips False, the final tick re-renders the full list.
    if (pipeline_status or {}).get("running"):
        return [html.Div(
            f"⏳ Processing {len(pages)} pages…",
            style={"color": "var(--muted)", "fontSize": "11px", "padding": "10px"},
        )]

    # store-loading just became False — all thumbnails are on disk.
    # Build the full card list exactly once.
    input_dir = project.get("input_dir")

    sel = (ui or {}).get("selected_page_index", 0)

    cards = []
    for i, page in enumerate(pages):
        filename = page.get("filename", "")
        is_blank = page.get("is_blank", False)
        transforms = page.get("transforms", {})

        thumb_src = None
        if input_dir and not is_blank:
            # No per-page exists()/stat() here: with 200+ pages on a network
            # drive those calls stall every re-render (this fires on each
            # poll tick during a batch). Thumbnails were ensured before
            # store-loading flipped False; the cache-buster changes whenever
            # the page's transforms change, i.e. whenever the thumbnail is
            # regenerated from a new processed result.
            v = abs(hash(str(transforms))) % 1_000_000
            thumb_src = f"/thumb/{filename}?v={v}"
        if is_blank:
            status = "pending"
        elif transforms:
            status = "done"
        else:
            status = "pending"

        # Page-number verification: suspect pages get the warning dot; the
        # detected (or inferred, in parens) printed number joins the footer.
        pn = page.get("page_number") or {}
        pn_label = None
        if pn.get("number") is not None:
            from pipeline.book.page_numbers import int_to_roman
            num_txt = int_to_roman(pn["number"]) if pn.get("kind") == "roman" \
                else str(pn["number"])
            pn_label = f"({num_txt})" if pn.get("status") == "inferred" \
                else f"#{num_txt}"
        if pn.get("status") == "suspect" and status == "done":
            status = "warning"

        cards.append(make_page_card(
            page_index=page.get("index", i),
            page_num=i + 1,
            thumb_src=thumb_src,
            status=status,
            selected=(i == sel),
            page_number_label=pn_label,
        ))

    return cards
