"""Callbacks: the list of what waits for the user, and settling an issue.

The browser's copy of the book has the issues; what a printed line looks like
and reads as is looked up on disk when its issue is shown."""
from __future__ import annotations

from pathlib import Path

from dash import ALL, Input, Output, Patch, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate

from callbacks.busy import BLOCK_CLICKS


def patch_issues(patch: Patch, input_dir) -> str | None:
    """Bring the browser's copy up to date with the issues and corrections on
    disk. Returns a notice when unshelve itself has open questions."""
    from store.book import BookError, read_book
    from store.issues import OPEN, UNSHELVE
    try:
        project = read_book(input_dir)
    except (BookError, OSError):
        return None
    patch["issues"] = project["issues"]
    for i, page in enumerate(project["pages"]):
        patch["pages"][i]["corrections"] = page["corrections"]
    asked = sum(i["state"] == OPEN and i["by"] == UNSHELVE
                for i in project["issues"])
    return (f"{asked} earlier correction(s) to the text no longer clearly fit. "
            f"They are listed under Issues.") if asked else None


def _place(project: dict, filename: str) -> int:
    return next((i for i, p in enumerate(project["pages"])
                 if p["filename"] == filename), 0)


def shown_issue(project: dict | None, ui: dict | None) -> dict | None:
    """The issue to show with the selected page: the one that was chosen, or
    else the first that is not settled."""
    from store.issues import unsettled
    pages = (project or {}).get("pages") or []
    sel = (ui or {}).get("selected_page_index", 0)
    if not 0 <= sel < len(pages):
        return None
    here = [i for i in project.get("issues") or []
            if i["page"] == pages[sel]["filename"]]
    chosen = next((i for i in here if i["id"] == (ui or {}).get("issue")), None)
    if chosen:
        return chosen
    return next((i for i in unsettled(project) if i in here), None)


# ── The list ──────────────────────────────────────────────────────────────────

@callback(
    Output("side-pipeline", "style"),
    Output("side-issues", "style"),
    Input("side-view", "value"),
)
def cb_side_view(view):
    hidden = {"display": "none"}
    return (hidden, {}) if view == "issues" else ({}, hidden)


@callback(
    Output("side-issues", "children"),
    Output("side-view", "data"),
    Input("store-project", "data"),
    Input("store-ui", "data"),
    Input("store-pipeline-status", "data"),
)
def cb_render_issue_list(project, ui, pipeline_status):
    if (pipeline_status or {}).get("running"):
        raise PreventUpdate
    from components.issues_panel import make_issue_list
    from pipeline.book.review import book_facts, open_reasons
    from store.issues import OPEN, unsettled
    project = project or {}
    pages, issues = project.get("pages") or [], project.get("issues") or []
    facts = book_facts(pages)
    waiting = [(i, reasons) for i, page in enumerate(pages)
               if (reasons := open_reasons(page, facts))]
    first = unsettled({"pages": pages, "issues": issues})
    ordered = first + [i for i in reversed(issues) if i not in first]
    sel = (ui or {}).get("selected_page_index", 0)
    corrections = pages[sel].get("corrections") or [] \
        if 0 <= sel < len(pages) else []
    shown = shown_issue(project, ui)
    count = sum(i["state"] == OPEN for i in issues) + len(waiting)
    return (make_issue_list({p["filename"]: i for i, p in enumerate(pages)},
                            ordered, waiting, corrections,
                            shown and shown["id"]),
            [{"label": "Pipeline", "value": "pipeline"},
             {"label": f"Issues ({count})" if count else "Issues",
              "value": "issues"}])


@callback(
    Output("store-ui", "data", allow_duplicate=True),
    Input({"type": "issue-row", "issue": ALL}, "n_clicks"),
    Input({"type": "review-row", "place": ALL}, "n_clicks"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_select_issue(issue_clicks, review_clicks, project):
    if not any((issue_clicks or []) + (review_clicks or [])):
        raise PreventUpdate
    from store.issues import find_issue
    p = Patch()
    if ctx.triggered_id["type"] == "review-row":
        p["issue"] = None
        p["selected_page_index"] = ctx.triggered_id["place"]
    else:
        issue = find_issue(project, ctx.triggered_id["issue"])
        p["issue"] = issue["id"]
        p["selected_page_index"] = _place(project, issue["page"])
    return p


# ── One issue ─────────────────────────────────────────────────────────────────

@callback(
    Output("issue-panel", "children"),
    Output("store-issue-shown", "data"),
    Input("store-project", "data"),
    Input("store-ui", "data"),
    Input("store-pipeline-status", "data"),
    State("store-issue-shown", "data"),
)
def cb_render_issue(project, ui, pipeline_status, shown):
    if (pipeline_status or {}).get("running"):
        raise PreventUpdate
    issue = shown_issue(project, ui)
    if issue is None:
        if shown is None:
            raise PreventUpdate
        return [], None
    from components.issues_panel import make_issue
    from store.issues import SETTLED, line_of, text_of
    text = at = picture = None
    if issue["kind"] == "text":
        try:
            text = text_of(project, issue["page"])
        except (OSError, KeyError):
            pass
        at = line_of(issue, text)
    more = sum(i["page"] == issue["page"] and i["state"] != SETTLED
               and i["id"] != issue["id"] for i in project["issues"])
    now = [project["input_dir"], issue, more, text and at is not None
           and [text.lines[at], [int(v) for v in text.boxes[at]]]]
    if now == shown:
        raise PreventUpdate
    if at is not None:
        picture = _line_picture(project, issue["page"], text.boxes, at)
    return make_issue(issue, more, picture,
                      None if at is None else text.lines[at],
                      readable=text is not None), now


def _line_picture(project: dict, filename: str, boxes: list[tuple],
                  at: int) -> str | None:
    """The printed line with its neighbours above and below, framed."""
    from PIL import Image, ImageDraw
    import numpy as np
    from config import CACHE_DIR_NAME
    from store.cache import ImageCache, numpy_to_b64
    path = ImageCache(Path(project["input_dir"]) / CACHE_DIR_NAME) \
        .processed_path(filename)
    try:
        image = Image.open(path).convert("RGB")
    except OSError:
        return None
    left, top, right, bottom = boxes[at]
    room = bottom - top
    # As wide as the text, so that it is always shown at the same size
    window = (max(0, int(min(b[0] for b in boxes) - room)),
              max(0, int(top - 1.3 * room)),
              min(image.width, int(max(b[2] for b in boxes) + room)),
              min(image.height, int(bottom + 1.3 * room)))
    part = image.crop(window)
    gap = max(3, room // 8)
    ImageDraw.Draw(part).rectangle(
        (left - window[0] - gap, top - window[1] - gap,
         right - window[0] + gap, bottom - window[1] + gap),
        outline=(160, 120, 80), width=3)
    return numpy_to_b64(np.asarray(part))


@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("store-ui", "data", allow_duplicate=True),
    Output("notify-area", "children", allow_duplicate=True),
    Output("store-pipeline-status", "data", allow_duplicate=True),
    Input({"type": "issue-answer", "choice": ALL, "issue": ALL}, "n_clicks"),
    State({"type": "issue-field", "issue": ALL}, "value"),
    State("store-project", "data"),
    prevent_initial_call=True,
    running=BLOCK_CLICKS,
)
def cb_answer_issue(n_clicks, fields, project):
    """Carry out the answer and go on to the next open issue."""
    if not any(n_clicks or []):
        raise PreventUpdate
    from callbacks.project_callbacks import _toast
    from store import issues
    from store.book import BookError
    from store.lock import BookBusy
    number, choice = ctx.triggered_id["issue"], ctx.triggered_id["choice"]
    folder, status, ui = project["input_dir"], no_update, Patch()
    try:
        issue = issues.find_issue(project, number)
        if choice == "reopen":
            ui["issue"] = number
            return issues.reopen(folder, number), ui, no_update, no_update
        added = (issue["kind"], choice) == ("missing scan", issues.FIXED)
        if added:
            _look_for_new_scans(folder, issue)
        after = issues.answer(folder, number, choice,
                              (fields or [""])[0] or "")
    except (BookBusy, BookError, OSError) as exc:
        return no_update, no_update, _toast(f"Not saved: {exc}", "error"), \
            no_update
    if added:
        from runtime import submit_pipeline
        from store.book import unprocessed_pages
        try:
            if unprocessed_pages(after):
                status = submit_pipeline(folder, only_new=True)
        except BookBusy as exc:
            return after, ui, _toast(str(exc), "warning"), no_update
    ui["issue"] = None
    left = [i for i in issues.unsettled(after) if i["state"] == issues.OPEN]
    if left:
        place = _place(after, issue["page"])
        # From this page on, and then from the start of the book
        following = next((i for i in left
                          if _place(after, i["page"]) >= place), left[0])
        ui["issue"] = following["id"]
        ui["selected_page_index"] = _place(after, following["page"])
    return after, ui, no_update, status


def _look_for_new_scans(folder: str, issue: dict) -> None:
    """The user has put the missing scan into the folder: add it to the book.
    Raises IssueError when there is none."""
    from store.book import open_book
    from store.issues import IssueError
    project = open_book(folder)
    if len(project["pages"]) <= (issue["scans"] or 0):
        raise IssueError(f"There is no new scan in the folder. Put it beside "
                         f"the others, with a name that comes right after "
                         f"{issue['page']}.")


@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area", "children", allow_duplicate=True),
    Input({"type": "undo-correction", "number": ALL}, "n_clicks"),
    State("store-ui", "data"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_undo_correction(n_clicks, ui, project):
    if not any(n_clicks or []):
        raise PreventUpdate
    from callbacks.project_callbacks import _toast
    from store.book import BookError
    from store.issues import undo_correction
    from store.lock import BookBusy
    page = project["pages"][ui["selected_page_index"]]
    correction = page["corrections"][ctx.triggered_id["number"]]
    try:
        return undo_correction(project["input_dir"], page["filename"],
                               correction), no_update
    except (BookBusy, BookError, OSError) as exc:
        return no_update, _toast(f"Not saved: {exc}", "error")


# ── Leaving a page out ────────────────────────────────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Output("notify-area", "children", allow_duplicate=True),
    Input("btn-leave-out", "n_clicks"),
    State("store-ui", "data"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def cb_leave_out(n_clicks, ui, project):
    sel, pages = (ui or {}).get("selected_page_index", 0), \
        (project or {}).get("pages") or []
    if not n_clicks or not 0 <= sel < len(pages):
        raise PreventUpdate
    from callbacks.project_callbacks import _toast
    from store.book import BookError, set_left_out
    from store.lock import BookBusy
    try:
        return set_left_out(project["input_dir"], pages[sel]["filename"],
                            not pages[sel].get("left_out")), no_update
    except (BookBusy, BookError, OSError) as exc:
        return no_update, _toast(f"Not saved: {exc}", "error")


@callback(
    Output("btn-leave-out", "children"),
    Output("btn-leave-out", "className"),
    Input("store-ui", "data"),
    Input("store-project", "data"),
)
def cb_render_leave_out(ui, project):
    pages = (project or {}).get("pages") or []
    sel = (ui or {}).get("selected_page_index", 0)
    if 0 <= sel < len(pages) and pages[sel].get("left_out"):
        return "✓ Left out", "btn btn-sm active"
    return "Leave out", "btn btn-sm"


# ── After an export ───────────────────────────────────────────────────────────

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Input("store-export-status", "data"),
    prevent_initial_call=True,
)
def cb_issues_after_export(status):
    """An export reads missing text first, which can raise questions."""
    from runtime import recall_open_book
    input_dir, _ = recall_open_book()
    if not status or status.get("running") or not status.get("format") \
            or not input_dir:
        raise PreventUpdate
    patch = Patch()
    patch_issues(patch, input_dir)
    return patch
