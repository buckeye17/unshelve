"""For callbacks that change the book: saving, and keeping clicks away."""
from dash import Output


def saved(change, project: dict, *args):
    """Save a decision: change(book folder, *args), one of store.book's
    functions. Returns None, or the notice to show when that failed; the
    page on screen must then stay as it is."""
    from callbacks.project_callbacks import _toast
    from store.book import BookError
    from store.lock import BookBusy
    if not project.get("input_dir"):
        return None
    try:
        change(project["input_dir"], *args)
    except (BookBusy, BookError, OSError) as exc:
        return _toast(f"Not saved: {exc}", "error")
    return None


# Block clicks while a change to one page is being applied. It takes seconds:
# the page is reprocessed and its page number read again. Any click that redraws
# the pipeline panel meanwhile (selecting a page, closing a section) puts the
# controls into the layout anew, which fires the same callback again, and Dash
# then drops the first call's answer: the change would be on disk, but not on
# screen.
BLOCK_CLICKS = [(Output("edit-busy", "className"), "edit-busy on", "edit-busy")]
