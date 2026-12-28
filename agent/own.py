"""The commands that run unshelve's own agent. They spend the user's money
with a model provider, or say how much, so they are on the command line only
and no tools of the MCP server: a coding agent runs them only when the user
asks for it.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Literal

from agent import commands, costs
from agent.book_run import (DEFAULT_EFFORT, DEFAULT_MODEL, Done, describe_work,
                            estimate_cost, layout_of, measured, out_of_date,
                            run_book, work_left)
from agent.chat import ModelError
from store.book import open_book

EXPECTED = (*commands.EXPECTED, costs.CostError, ModelError)

Effort = Literal["low", "medium", "high", "xhigh", "max"]


def run(book: str, *, model: str = DEFAULT_MODEL,
        effort: Effort = DEFAULT_EFFORT, proofread: bool = False,
        export: list[str] | None = None, overwrite: bool = False,
        limit: float | None = None) -> bool:
    """Let unshelve's own agent take a book through its work: process it,
    settle the pages in Review, look over the others, with *proofread* compare
    the text with the print, and *export* the formats named (pdf, epub, text)
    when nothing waits for the user. This costs money. The estimate comes
    first, and the run pauses before 1.5 times that, or before *limit* dollars.
    Run it again to go on, also after settling issues in the web app."""
    formats = tuple(export or ())
    unknown = set(formats) - {"pdf", "epub", "text"}
    if unknown:
        raise commands.Refused(f"There is no format {', '.join(unknown)}. "
                               f"There are: pdf, epub, text.")
    return run_book(commands._folder(book), model, effort,
                    proofread=proofread, export=formats, overwrite=overwrite,
                    limit=limit, say=_say).paused is None


def estimate(book: str, *, model: str = DEFAULT_MODEL,
             effort: Effort = DEFAULT_EFFORT, proofread: bool = False,
             export: list[str] | None = None) -> str:
    """What run would cost for a processed book, from the measured costs of
    the model. Nothing is sent to a model. The options are those of run."""
    project = open_book(commands._folder(book))
    missing = len(commands.unprocessed_pages(project))
    if missing:
        raise commands.Refused(f"{missing} page(s) are still to be processed, "
                               f"and only then it is known which need work. "
                               f"Processing costs nothing.")
    price, result = costs.price_of(model), measured(model, effort)
    epub = "epub" in (export or ())
    work = work_left(project, Done(project["input_dir"]), proofread, epub,
                     layout_of(project) if epub and not proofread else None)
    text = describe_work(work, result, estimate_cost(result, work))
    if result is None:
        text += f"\n{model} with effort {effort}: run calibrate to measure it."
    elif warning := out_of_date(result, price):
        text += f"\n{warning}"
    return text


def calibrate(*, model: str = DEFAULT_MODEL, effort: Effort = DEFAULT_EFFORT,
              whole_book: bool = False) -> bool:
    """Measure what a model costs on about 40 pages of books from the library,
    and how well it does; at most $11. Then estimates and limits are known.
    With *whole_book* also take one book from its scans to the finished files,
    to see how close its estimate is: this costs many times more, and is
    limited to 3 times the estimate."""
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
        costs.save("settings", {**costs.load("settings"),
                                "month_limit": limit})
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
