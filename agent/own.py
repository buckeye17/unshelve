"""The commands that run unshelve's own agent. They spend the user's money
with a model provider, or say how much, so they are on the command line only
and no tools of the MCP server: a coding agent runs them only when the user
asks for it.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Literal

from agent import commands, costs
from agent.book_run import (DEFAULT_EFFORT, DEFAULT_MODEL, Done, choose,
                            cost_of_second, describe_work, estimate_cost,
                            layout_of, lines_to_read_again, measured_together,
                            run_book, warnings, work_left)
from agent.chat import ModelError
from agent.jobs import BOOK, CLEAN, FLAGGED, SETUP, TEXT
from store.book import open_book

EXPECTED = (*commands.EXPECTED, costs.CostError, ModelError)

Effort = Literal["low", "medium", "high", "xhigh", "max"]

# What the kinds of work are called in *models*
WORK = {"setup": SETUP, "review": FLAGGED, "look-over": CLEAN, "proofread": TEXT,
        "chapters": BOOK}


def by_kind(models: dict | None, effort: str) -> dict[str, tuple[str, str]]:
    """*models* as given on the command line: the kind of work, and its model
    or model:effort. *effort* is for those that name none."""
    found = {}
    for name, value in (models or {}).items():
        if name not in WORK:
            raise commands.Refused(f"There is no kind of work {name}. There "
                                   f"are: {', '.join(WORK)}.")
        model, colon, own = str(value).partition(":")
        if colon and own not in Effort.__args__:
            raise commands.Refused(f"There is no effort {own!r}. There are: "
                                   f"{', '.join(Effort.__args__)}.")
        found[WORK[name]] = model, own or effort
    return found


def run(book: str, *, model: str | None = None,
        effort: Effort = DEFAULT_EFFORT, models: dict | None = None,
        proofread: bool = False, export: list[str] | None = None,
        overwrite: bool = False, limit: float | None = None) -> bool:
    """Let unshelve's own agent take a book through its work: choose the tools
    and settings on sample pages, unless that is done, process the book,
    settle the pages in Review, look over the others, with *proofread* compare
    the text with the print, and *export* the formats named (pdf, epub, text)
    when nothing waits for the user. *model* does all kinds of work; without
    it, GLM-5.3 Flash on Fireworks does them, and Claude Opus the setup and
    the pages in Review. *models* gives kinds of work a model of their own, and an effort
    if wanted, such as review=claude-opus-5-6 proofread=claude-sonnet-5-6:high;
    the kinds are setup, review, look-over, proofread and chapters. This costs money.
    The estimate comes first, and the run pauses before 1.5 times that, or
    before *limit* dollars. Run it again to go on, also after settling issues
    in the web app."""
    formats = tuple(export or ())
    unknown = set(formats) - {"pdf", "epub", "text"}
    if unknown:
        raise commands.Refused(f"There is no format {', '.join(unknown)}. "
                               f"There are: pdf, epub, text.")
    return run_book(commands._folder(book), model, effort,
                    models=by_kind(models, effort), proofread=proofread,
                    export=formats, overwrite=overwrite, limit=limit,
                    say=_say).paused is None


def estimate(book: str, *, model: str | None = None,
             effort: Effort = DEFAULT_EFFORT, models: dict | None = None,
             proofread: bool = False, export: list[str] | None = None) -> str:
    """What run would cost for a processed book, from the measured costs of
    the models. Nothing is sent to a model. The options are those of run."""
    project = open_book(commands._folder(book))
    missing = len(commands.unprocessed_pages(project))
    if missing:
        raise commands.Refused(f"{missing} page(s) are still to be processed, "
                               f"and only then it is known which need work. "
                               f"Processing costs nothing.")
    engines = choose(model, effort, by_kind(models, effort))
    epub = "epub" in (export or ())
    work = work_left(project, Done(project["input_dir"]), proofread, epub,
                     layout_of(project) if epub and not proofread else None)
    done = Done(project["input_dir"])
    again = cost_of_second(engines, lines_to_read_again(project, done, engines),
                           len(work[TEXT]))
    known = estimate_cost(measured_together(engines), work)
    unmeasured = dict.fromkeys(
        f"{engine.price.model} with effort {engine.effort}: run calibrate to "
        f"measure it." for kind, engine in engines.items()
        if work.get(kind) and engine.result is None)
    return "\n".join([
        describe_work(work, engines, None if known is None else known + again,
                      again),
        *unmeasured, *warnings(engines, work)])


def calibrate(*, model: str = DEFAULT_MODEL, effort: Effort = DEFAULT_EFFORT,
              whole_book: bool = False) -> bool:
    """Measure what a model costs on about 40 pages of books from the library,
    and how well it does; at most $11. Then estimates and limits are known.
    With *whole_book* also take one book from its scans to the finished files,
    to see how close its estimate is: this costs many times more, and is
    limited to 3 times the estimate. Without *model* it measures GLM-5.3 Flash;
    Claude Opus, which run uses for the pages in Review, is measured by
    itself."""
    from agent.calibrate import calibrate as measure
    return measure(model, effort, whole_book, say=_say)


def spending(*, month: str | None = None, limit: float | None = None,
             no_limit: bool = False) -> str:
    """What unshelve's own agent has cost in a *month* (such as 2026-12; the
    present one if not given), by book and kind of work. *limit* sets the most
    it may cost per month, in dollars, for all books together; *no_limit*
    takes that away."""
    if limit is not None and no_limit:
        raise commands.Refused("Give either limit or no-limit.")
    if limit is not None and limit < 0:
        raise commands.Refused("A limit can't be below 0.")
    if limit is not None or no_limit:
        costs.set_month_limit(limit)
    month = month or costs.this_month()
    entries = [e for e in costs.logged() if e["at"].startswith(month)]
    lines = [f"{month}: ${sum(map(costs.spent, entries)):.2f} in "
             f"{len(entries)} calls"]
    for title, key in (("By book", "book"), ("By kind of work", "job"),
                       ("By model", "model")):
        sums: dict[str, float] = defaultdict(float)
        for entry in entries:
            sums[entry[key]] += costs.spent(entry)
        if sums:
            lines += [f"{title}:", *(
                f"  {name}: ${cost:.2f}" for name, cost in
                sorted(sums.items(), key=lambda pair: -pair[1]))]
    most = costs.month_limit()
    lines.append("Limit per month: " + (
        f"${most:.2f}" if most is not None else "none"))
    lines.append(f"Every call: {costs.log_file()}")
    return "\n".join(lines)


def _say(text: str) -> None:
    print(text, flush=True)


OWN = (run, estimate, calibrate, spending)
