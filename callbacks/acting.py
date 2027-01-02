"""For callbacks that change something: what can go wrong, telling the user,
and keeping clicks away meanwhile."""
from __future__ import annotations

import time
from uuid import uuid4

from dash import Output, ctx, html
from dash.exceptions import PreventUpdate

from agent.book_queue import QueueError
from agent.chat import ModelError
from agent.costs import CostError
from agent.pictures import NoPicture
from pipeline.edits import EditRefused
from store.book import BookError
from store.lock import BookBusy

# Their texts are for the user
EXPECTED = (BookError, BookBusy, EditRefused, QueueError, CostError,
            ModelError, NoPicture, OSError)


def notice(text: str, wrong: bool = False) -> list:
    """For the line under the head of the page."""
    # A new key: the browser mounts it anew and it is shown for its full time
    return [html.P(text, key=uuid4().hex,
                   className="notice wrong" if wrong else "notice",
                   role="alert" if wrong else "status")]


def redraw() -> float:
    """For the store "refresh": show the screen as things stand now."""
    return time.time()


def pressed(n_clicks) -> None:
    """End the callback unless something was clicked: it also runs when a
    screen with its buttons is put up."""
    if not (any(n_clicks) if isinstance(n_clicks, list) else n_clicks) \
            or not ctx.triggered_id:
        raise PreventUpdate


# Changing a page takes seconds: it is processed again
BLOCK_CLICKS = [(Output("busy", "className"), "busy on", "busy")]
