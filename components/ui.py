"""What every screen of the web app is typed with: sheets, keys and the scale.

What is pressed looks like a key of a typewriter and says on it what it does.
What is underlined leads to another screen. Nothing else has either look."""
from __future__ import annotations

from dash import html
import dash_mantine_components as dmc

_NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven",
            "eight", "nine", "ten", "eleven", "twelve")


# ── Words ─────────────────────────────────────────────────────────────────────

def in_words(number: int) -> str:
    """As in "all ten"."""
    return _NUMBERS[number] if number < len(_NUMBERS) else str(number)


def count(number: int, what: str) -> str:
    """As in "3 pages"."""
    return f"{number} {what}{'' if number == 1 else 's'}"


def dollars(amount: float) -> str:
    return f"${amount:.2f}"


# ── Pressing ──────────────────────────────────────────────────────────────────

_NAMES = {"ArrowLeft": "the left arrow", "ArrowRight": "the right arrow"}


def key(cap: str, label: str, id_=None, href: str | None = None,
        main: bool = False, **more):
    """A button. The keyboard presses it too, with *cap* (assets/keyboard.js):
    a letter, or Enter for the *main* one, which is suggested. That is told
    when the mouse rests on it. *href* makes it lead to another screen."""
    pressed_by = more.setdefault("data-key", cap)
    if pressed_by:
        more["data-tip"] = f"Or press {_NAMES.get(pressed_by, pressed_by)}"
        more["aria-keyshortcuts"] = pressed_by
    if id_:
        more["id"] = id_
    look = " ".join(filter(None, (
        "press", "main" if main else "", more.pop("className", ""))))
    if href:
        return dmc.Anchor(label, href=href, refresh=False, underline="never",
                          className=look, **more)
    return dmc.UnstyledButton(label, className=look, n_clicks=0, **more)


def answer(number: int, questions: int, follow_up: int, cap: str = "Enter"):
    """The button to the questions of a book, or once all of them are flagged
    for *follow_up*, to those."""
    if questions == follow_up:
        return see_follow_ups(number, cap, main=cap == "Enter")
    return key(cap, f"Answer the question{'s' * (questions - follow_up > 1)}",
               href=f"/book/{number}/questions", main=cap == "Enter")


def see_follow_ups(number: int, cap: str, main: bool = False):
    return key(cap, "See the follow-ups", href=f"/book/{number}/follow-up",
               main=main)


def quiet(label, id_=None, pressed: bool | None = None,
          href: str | None = None, **more):
    """A small button, for what is beside a text or in a table. *pressed*: one
    of several to choose from, and whether it is chosen."""
    if href:
        return dmc.Anchor(label, href=href, refresh=False, underline="never",
                          className="quiet", **more)
    if pressed is not None:
        more["aria-pressed"] = "true" if pressed else "false"
    if id_:
        more["id"] = id_
    return dmc.UnstyledButton(label, className="quiet", n_clicks=0, **more)


def name_to_copy(name: str):
    """What a file is to be called, with a button that copies it
    (assets/keyboard.js)."""
    return html.Span([html.Code(name), quiet(
        "Copy", **{"data-copy": name, "aria-label": f"Copy {name}"})],
        className="to-copy")


def link(label, href: str, **more):
    return dmc.Anchor(label, href=href, refresh=False, className="link",
                      underline="always", **more)


def keys(*children):
    return html.Div([child for child in children if child is not None],
                    className="keys")


# ── Paper ─────────────────────────────────────────────────────────────────────

def sheet(children, label: str, wide: bool = False, className: str = ""):
    return html.Section(children, className=" ".join(filter(None, (
        "sheet", "wide" if wide else "", className))),
        **{"aria-label": label})


def heading(text):
    return html.H1(text)


def title(text):
    return html.H2(text)


def soft(*children):
    return html.P(list(children), className="soft")


def typed(lines: list[str], going_on: bool = True):
    """Lines as they come out of the machine; the last one is being typed."""
    if not lines:
        return None
    *before, last = lines
    return html.Div([
        *(html.P(line, className="soft") for line in before),
        html.P([last, html.Span(className="caret", **{"aria-hidden": "true"})
                if going_on else None])], className="typed")


def marked(parts: list[tuple[str, bool]]) -> list:
    """Words, with those that differ marked (corrections.word_changes)."""
    out: list = []
    for text, differs in parts:
        out += [html.Mark(text, dir="auto", className="differs") if differs else text, " "]
    return out[:-1]


_AROUND = 3     # words kept beside a marked one


def excerpt(parts: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """The marked words with only a few beside them."""
    if not any(differs for _, differs in parts):
        words = " ".join(text for text, _ in parts).split()
        return [(" ".join(words[:12]) + "…" * (len(words) > 12), False)]
    out = []
    for i, (text, differs) in enumerate(parts):
        words = text.split()
        if not differs and len(words) > (_AROUND if i in (0, len(parts) - 1)
                                         else 2 * _AROUND):
            before = words[:_AROUND] if i else []
            after = words[-_AROUND:] if i < len(parts) - 1 else []
            text = " ".join([*before, "…", *after])
        out.append((text, differs))
    return out


# ── The scale ─────────────────────────────────────────────────────────────────

def scale(pages: int, label: str, here: float | None = None, asked=(),
          changed=(), done: float | None = None, href: str | None = None):
    """The pages of the book from left to right, like the scale over the paper
    in a typewriter: where one is (*here*), where the user is *asked*, where
    something was *changed*, and how far the work is *done*. *href* is the
    address of a page without its number, for a click on the scale."""
    if pages < 1:
        return None

    def at(page: float) -> dict:
        return {"left": f"{(page - 1) / max(1, pages - 1) * 100:.2f}%"}
    step = next(s for s in (1, 5, 10, 20, 50, 100, 200, 500)
                if pages / s <= 60)
    numbered = next(s for s in (1, 5, 10, 25, 50, 100, 200, 500, 1000)
                    if pages / s <= 9)
    ticks: list = [html.Div(className="scale-line")]
    if done:
        ticks.append(html.Div(className="scale-done",
                              style={"width": at(done)["left"]}))
    for page in range(1, pages + 1):
        big = page == 1 or page % numbered == 0
        if big or page % step == 0:
            ticks.append(html.Div(className="tick big" if big else "tick",
                                  style=at(page)))
        # The first number would run into one that follows closely
        if big and (page == 1 or (page - 1) / pages > .03):
            ticks.append(html.Div(page, className="number", style=at(page)))
    changed = set(changed)
    if len(changed) > pages / 2:
        changed = set()     # nearly everywhere: marks would tell nothing
    for page in sorted(changed):
        ticks.append(html.Div(className="change", style=at(page)))
    for page in sorted(set(asked)):
        ticks.append(html.Div(className="ask", style=at(page)))
    if here:
        ticks.append(html.Div(className="here", style=at(here)))
    more = {"data-href": href, "data-pages": str(pages)} if href else {}
    return html.Div(ticks, className="scale" + " goes" * bool(href),
                    role="img", **{"aria-label": label}, **more)


# ── Tables ────────────────────────────────────────────────────────────────────

def table(head: list[tuple[str, str]], rows: list, className: str = ""):
    """*head*: each column's name and width."""
    return html.Div(html.Table([
        html.Thead(html.Tr([html.Th(name, scope="col", style={"width": width})
                            for name, width in head])),
        html.Tbody(rows)], className=f"table {className}".strip()),
        className="scrolls")
