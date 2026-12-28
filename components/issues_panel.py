"""What waits for the user: the list in the right column, and the panel over the
page where one issue is settled."""
from __future__ import annotations

from dash import html
import dash_mantine_components as dmc

from pipeline.book.corrections import word_changes
from store.issues import (AGENT, AS_READ, DROP, FINE, FIXED, LEAVE_OUT, OPEN,
                          OWN, RECOMMENDED, SETTLED, WITH_AGENT)

TITLES = {"text": "Text", "page": "Page", "missing scan": "Missing scan",
          "duplicate scan": "Duplicate scan"}

# Per kind: (answer, button, what it does)
_CHOICES = {
    "page": [
        (FINE, "Fine as it is", "Nothing is wrong with this page"),
        (FIXED, "I have fixed it", "You have put it right with the settings "
                                   "of this page"),
        (AGENT, "Leave it to the agent", "The agent does what your note says "
                                         "when it goes on with the book"),
    ],
    "missing scan": [
        (FINE, "Go on without it", "Nothing is missing, or it can't be had"),
        (FIXED, "I have added it", "The scan is in the folder now, under a "
                                   "name that puts it in its place"),
    ],
    "duplicate scan": [
        (LEAVE_OUT, "Leave this one out", "The other copy stays in the book"),
        (FINE, "Keep this one", "This page stays in the book"),
    ],
}


# ── The list ──────────────────────────────────────────────────────────────────

def make_issue_list(places: dict[str, int], issues: list[dict],
                    waiting: list[tuple[int, list[str]]],
                    corrections: list[dict], selected: int | None) -> list:
    """*places* are the pages' places by file name, *waiting* the pages in
    Review for other reasons, *corrections* those of the selected page."""
    def rows(state):
        return [_issue_row(i, places.get(i["page"], 0), i["id"] == selected)
                for i in issues if i["state"] == state]
    sections = [
        ("To settle", rows(OPEN)),
        ("Left to the agent", rows(WITH_AGENT)),
        ("Pages in Review", [html.Div([
            html.Span(f"p.{place + 1}", className="issue-row-page"),
            html.Span(" · ".join(reasons)),
        ], id={"type": "review-row", "place": place}, n_clicks=0,
            className="issue-row") for place, reasons in waiting]),
        ("Text corrected on this page", [_correction_row(c, i) for i, c
                                         in enumerate(corrections)]),
        ("Settled", rows(SETTLED)),
    ]
    shown = [html.Div([
        html.Div(f"{title} ({len(entries)})", className="issue-section"),
        *entries]) for title, entries in sections if entries]
    if not rows(OPEN) and not waiting:
        shown.insert(0, html.Div("Nothing waits for you.",
                                 className="issue-none"))
    return shown


def _issue_row(issue: dict, place: int, selected: bool) -> html.Div:
    says = issue["answer"] if issue["state"] == SETTLED else issue["saw"]
    return html.Div([
        html.Span(f"p.{place + 1}", className="issue-row-page"),
        html.Span(f"{TITLES[issue['kind']]}: {says}"),
    ], id={"type": "issue-row", "issue": issue["id"]}, n_clicks=0,
        title=says, className="issue-row" + (" selected" if selected else ""))


def _correction_row(correction: dict, number: int) -> html.Div:
    by = "you" if correction["by_user"] else correction["by"]
    if correction["read"] == correction["text"]:
        says = [html.Div(correction["text"]), f"right as it was read, by {by}"]
    else:
        before, after = word_changes(correction["read"], correction["text"])
        says = [html.Div(marked(before), className="issue-was"),
                html.Div(marked(after) or "(no text)"), f"by {by}"]
    return html.Div([
        html.Div(says, style={"flex": "1", "minWidth": "0"}),
        html.Button("Undo", id={"type": "undo-correction", "number": number},
                    className="btn btn-sm", n_clicks=0,
                    title="Take this correction back"),
    ], className="correction-row")


def marked(parts: list[tuple[str, bool]]) -> list:
    out: list = []
    for text, differs in parts:
        out += [html.Mark(text) if differs else text, " "]
    return out[:-1]


# ── One issue ─────────────────────────────────────────────────────────────────

def make_issue(issue: dict, more: int, picture: str | None,
               reads: str | None, readable: bool) -> list:
    """*more* open issues are on the same page. For a text issue: *picture* of
    the printed line, what it *reads* now (None: it is no longer there), and
    whether the page's text is *readable* at the moment."""
    head = [html.Span(TITLES[issue["kind"]], className="issue-kind"),
            html.Span(issue["saw"], className="issue-saw")]
    body: list = [html.Div(head)]
    if issue["recommends"]:
        body.append(html.Div(["Recommended: ", issue["recommends"]]))
    if issue["note"]:
        body.append(html.Div(["Your note: ", issue["note"]]))
    if issue["kind"] == "text":
        body += _text_lines(issue, picture, reads)
    if issue["state"] == SETTLED:
        body.append(html.Div(["Settled: ", issue["answer"]]))
        buttons = [_button("reopen", "Ask again", "Take the answer back",
                           issue)]
    elif issue["kind"] == "text":
        buttons = _text_answers(issue, reads if readable else issue["read"])
    else:
        buttons = [dmc.Textarea(
            id={"type": "issue-field", "issue": issue["id"]}, size="xs",
            placeholder="A note, if you want to leave one", autosize=True,
            minRows=1, maxRows=4, value=issue["note"],
            style={"flex": "1 1 100%"},
        )] if issue["kind"] == "page" else []
        buttons += [_button(choice, label, title, issue, first=k == 0)
                    for k, (choice, label, title)
                    in enumerate(_CHOICES[issue["kind"]])]
    body.append(html.Div(buttons, className="issue-answers"))
    foot = f"Raised by {issue['by'] or 'unknown'}, {issue['at'][:10]}"
    if more:
        foot += f". {more} more on this page"
    body.append(html.Div(foot, className="issue-foot"))
    return body


def _text_lines(issue: dict, picture: str | None, reads: str | None) -> list:
    rows: list = []
    # A settled line reads as corrected by now: show what was asked about
    read = issue["read"] if reads is None or issue["state"] == SETTLED \
        else reads
    if picture:
        rows.append(html.Img(src=picture, className="issue-print",
                             alt="The printed line"))
    if read is None:
        return rows
    before, after = [(read, False)], None
    if issue["text"] is not None:
        before, after = word_changes(read, issue["text"])
    rows.append(html.Div([html.Span("Read as", className="issue-label"),
                          html.Span(marked(before))]))
    if after is not None:
        rows.append(html.Div([
            html.Span("Recommended", className="issue-label"),
            html.Span(marked(after) or "(no text: this is no print)")]))
    return rows


def _text_answers(issue: dict, reads: str | None) -> list:
    if reads is None:
        return [_button(DROP, "Drop it", "Nothing is left to correct", issue,
                        first=True)]
    suggested = issue["text"]
    answers = [dmc.TextInput(
        id={"type": "issue-field", "issue": issue["id"]}, size="xs",
        value=suggested or reads, label="Your own text for this line",
        style={"flex": "1 1 100%"})]
    if suggested is not None:
        answers.append(_button(RECOMMENDED, "Use the recommended text",
                               "Correct the line as recommended", issue,
                               first=True))
    return answers + [
        _button(OWN, "Use my text", "Correct the line to what is in the field",
                issue, first=suggested is None),
        _button(AS_READ, "Right as it was read", "Change nothing", issue)]


def _button(choice: str, label: str, title: str, issue: dict,
            first: bool = False) -> html.Button:
    return html.Button(
        label, title=title, n_clicks=0,
        id={"type": "issue-answer", "choice": choice, "issue": issue["id"]},
        className="btn btn-sm" + (" btn-accent" if first else ""))
