"""Page strip component — vertical scrollable filmstrip of page thumbnails."""
from __future__ import annotations
from dash import html, dcc
import dash_mantine_components as dmc


def build_page_strip_layout() -> html.Div:
    """Returns the static page-strip shell.  The cards list is populated
    by cb_render_page_strip (rendering callback)."""
    return html.Div([
        html.Div("PAGES", className="page-strip-header"),
        # Filter: all pages, or only the ones that need a human look
        # (unconfirmed page order, blank suggestions awaiting review).
        dmc.SegmentedControl(
            id="page-strip-filter",
            value="all",
            data=[{"label": "All", "value": "all"},
                  {"label": "Review", "value": "review"}],
            size="xs",
            fullWidth=True,
            style={"margin": "6px 8px 2px", "flexShrink": "0"},
        ),
        html.Div(id="thumb-gen-indicator",
                 style={"fontSize": "10px", "color": "var(--muted)",
                        "padding": "0 8px 4px", "minHeight": "16px"}),
        dcc.Loading(
            id="loading-page-strip",
            type="circle",
            color="#a07850",
            parent_style={
                "flex": "1",
                "minHeight": "0",
                "display": "flex",
                "flexDirection": "column",
            },
            children=html.Div(
                id="page-strip-scroll",
                className="page-strip-scroll",
                children=[],
            ),
        ),
    ], className="page-strip-outer")


def make_page_card(
    page_index: int,
    page_num: int,
    thumb_src: str | None,
    status: str = "pending",
    selected: bool = False,
    is_processing: bool = False,
    page_number_label: str | None = None,
    blank_label: str | None = None,
    left_out: bool = False,
    review_reasons: list[str] | None = None,
) -> html.Div:
    """Build a single page thumbnail card.

    The card intentionally contains no DMC portal components (dmc.Menu etc.)
    because mounting many portals in a large list triggers a React crash in
    DMC v0.14.  Page-level operations (reorder, delete, insert) should be
    surfaced from the editor panel instead.

    status ∈ 'pending' | 'done' | 'processing' | 'warning' | 'error'
    *page_number_label* is the detected printed page number, e.g. "#214",
    "#xii", or "(215)" for an inferred one.
    *blank_label* marks blank pages: "blank" (user-confirmed) or "blank?"
    (detected, awaiting review). *left_out*: the page is not in the book.
    *review_reasons* says why the page needs a human look; shown as a
    small line under the footer.
    """
    sel_class    = " selected" if selected else ""
    if left_out:
        sel_class += " left-out"
        blank_label = "left out"
    status_class = f"page-card-status {status}"

    thumb = html.Img(
        src=thumb_src or "",
        className="page-card-thumb",
        style={
            "display": "block" if thumb_src else "none",
            "minHeight": "0",
            "height": "80px",
        },
    )
    placeholder = html.Div(
        style={
            "width": "100%", "height": "80px",
            "background": "var(--border-2)",
            "display": "none" if thumb_src else "flex",
            "alignItems": "center", "justifyContent": "center",
            "color": "var(--muted)", "fontSize": "10px",
        },
        children="No preview",
    )

    # Use a simple CSS dot for status; swap to DMC Loader only while
    # actively processing (just one component, no portal, no children).
    if is_processing:
        status_indicator = dmc.Loader(size="xs", color="#a07850")
    else:
        status_indicator = html.Div(className=status_class)

    children = [
        thumb,
        placeholder,
        html.Div([
            html.Span(f"p.{page_num}", className="page-card-num"),
            html.Span(blank_label or page_number_label or "",
                      className="page-card-blank" if blank_label
                      else "page-card-pagenum"),
            status_indicator,
        ], className="page-card-footer"),
    ]
    if review_reasons:
        children.append(html.Div(" · ".join(review_reasons),
                                 className="page-card-review"))

    return html.Div(
        id={"type": "page-card", "index": page_index},
        className=f"page-card{sel_class}",
        n_clicks=0,
        children=children,
    )
