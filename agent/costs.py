"""What the built-in agent spends: prices, the log of every call, and limits.

Each call to a model goes into costs.jsonl in the user's own unshelve folder
(~/.unshelve, or UNSHELVE_HOME), whichever book it was for, because a month's
limit covers them all. Costs are the provider's token counts times the prices
in prices.json, which says when they were checked.
"""
from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from agent.chat import Tokens
from store.files import replace_file
from store.lock import BookBusy, acquire

# The most a model may write in one step, with its thinking
MOST_OUTPUT = 16_000
# With less than this it can't finish a thought, so the call is not made
LEAST_OUTPUT = 1_000
# What the first step on a page may write whatever the page's limit is: a page
# that is not even looked at is of no use
_FIRST_OUTPUT = 4_000


class CostError(Exception):
    """The text says what is missing or wrong."""


def home() -> Path:
    folder = Path(os.environ.get("UNSHELVE_HOME") or Path.home() / ".unshelve")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ── Prices ────────────────────────────────────────────────────────────────────

class Price(NamedTuple):
    """US dollars per million tokens."""
    model: str
    provider: str
    checked: str
    rates: dict
    long_from: int | None = None
    long: dict | None = None

    def _rates(self, input_tokens: int) -> dict:
        return self.long if self.long_from is not None \
            and input_tokens > self.long_from else self.rates

    def cost(self, tokens: Tokens) -> float:
        rate = self._rates(tokens.input)
        return (tokens.fresh * rate["input"] + tokens.written * rate["written"]
                + tokens.read * rate["read"]
                + tokens.output * rate["output"]) / 1e6

    def output_for(self, dollars: float, input_tokens: int,
                   cached: int = 0) -> int:
        """How many output tokens *dollars* pay for after the input, of which
        *cached* tokens come from the cache and the rest is put into it, the
        dearest that can happen to it."""
        spare = dollars - self.cost(Tokens(
            written=input_tokens - cached, read=cached))
        return math.floor(spare * 1e6 / self._rates(input_tokens)["output"])


@lru_cache(maxsize=1)
def _price_table() -> dict:
    return json.loads((Path(__file__).parent / "prices.json").read_text("utf-8"))


def models() -> list[str]:
    return list(_price_table()["models"])


def price_of(model: str) -> Price:
    """As it is today."""
    table = _price_table()
    entry = dict(table["models"].get(model) or {})
    if not entry:
        raise CostError(f"There is no price for the model {model}, so its cost "
                        f"can't be limited. There are: {', '.join(models())}. "
                        f"Others go into agent/prices.json.")
    for day, changed in sorted(entry.pop("from", {}).items()):
        if day <= _now()[:10]:
            entry.update(changed)
    return Price(model, entry.pop("provider"), table["checked"],
                 long_from=entry.pop("long_from", None),
                 long=entry.pop("long", None), rates=entry)


# ── The log ───────────────────────────────────────────────────────────────────

def log_file() -> Path:
    return home() / "costs.jsonl"


def log(**entry) -> None:
    with open(log_file(), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": _now(), **entry}, ensure_ascii=False) + "\n")


def logged() -> list[dict]:
    """Every call, oldest first. A line that can't be read is an error: a
    limit must not rest on part of the log."""
    try:
        lines = log_file().read_text("utf-8").splitlines()
    except FileNotFoundError:
        return []
    found = []
    for number, line in enumerate(lines, 1):
        try:
            found.append(json.loads(line))
        except ValueError:
            raise CostError(f"Line {number} of {log_file()} can't be read. "
                            f"Repair or remove it, so that the spending can "
                            f"be counted.") from None
    return found


def spent(entry: dict) -> float:
    """What a call cost, or may have cost where the answer never came."""
    return entry["cost"] + entry.get("maybe", 0.0)


def this_month() -> str:
    return _now()[:7]


def spent_in_month(month: str | None = None) -> float:
    """*month* is written as 2026-12; the present one if not given."""
    month = month or this_month()
    return sum(spent(e) for e in logged() if e["at"].startswith(month))


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ── The user's settings and the measured costs ────────────────────────────────

def load(name: str) -> dict:
    """The content of <name>.json in the user's unshelve folder."""
    path = home() / f"{name}.json"
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        raise CostError(f"{path} can't be read.") from None


def save(name: str, content: dict) -> None:
    replace_file(home() / f"{name}.json", lambda temp: temp.write_text(
        json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8"))


def month_limit() -> float | None:
    return load("settings").get("month_limit")


def set_month_limit(dollars: float | None) -> None:
    save("settings", {**load("settings"), "month_limit": dollars})


# ── Limits ────────────────────────────────────────────────────────────────────

@dataclass
class Limit:
    name: str           # "this book", as in "the limit for this book"
    amount: float
    spent: float = 0.0


class OverLimit(Exception):
    """The next call could go over a limit, so it was not made."""

    def __init__(self, limit: Limit) -> None:
        super().__init__(f"The limit of ${limit.amount:.2f} for {limit.name} "
                         f"is reached (${limit.spent:.2f} spent; the next "
                         f"call could go over it).")
        self.limit = limit


@dataclass
class Spending:
    """What one model spends in a run. No limit can be overshot: before a call
    the most that it could cost is added to what is spent, and its output is
    held to what is left."""
    price: Price
    effort: str
    limits: list[Limit] = field(default_factory=list)
    total: float = 0.0

    def most_output(self, input_tokens: int, cached: int = 0,
                    page: Limit | None = None) -> int:
        """How much the next call may write. Raises OverLimit. *cached*: what
        the call before had as input, which the cache still has. That is all
        but certain, so the limit of a *page* counts on it, or a few dear
        looks that never happen would use it up; the others don't."""
        allowed = MOST_OUTPUT
        for limit in self.limits:
            allowed = min(allowed, self.price.output_for(
                limit.amount - limit.spent, input_tokens))
            if allowed < LEAST_OUTPUT:
                raise OverLimit(limit)
        if page:
            room = self.price.output_for(page.amount - page.spent,
                                         input_tokens, cached)
            if not page.spent:
                room = max(room, _FIRST_OUTPUT)
            if room < LEAST_OUTPUT:
                raise OverLimit(page)
            allowed = min(allowed, room)
        return allowed

    def add(self, tokens: Tokens, about: dict, page: Limit | None = None,
            ended: str = "") -> float:
        """Log a call and count it."""
        cost = self.price.cost(tokens)
        self._count(cost, page)
        log(**about, model=self.price.model, effort=self.effort,
            **tokens._asdict(), cost=round(cost, 6), ended=ended)
        return cost

    def add_lost(self, input_tokens: int, output: int, about: dict) -> None:
        """A call that was sent and never answered: it counts with the most
        it can have cost. The page can't help it, so its own limit is spared.
        """
        most = self.price.cost(Tokens(written=input_tokens, output=output))
        self._count(most, None)
        log(**about, model=self.price.model, effort=self.effort,
            **Tokens()._asdict(), cost=0.0, maybe=round(most, 6),
            ended="no answer")

    def _count(self, cost: float, page: Limit | None) -> None:
        self.total += cost
        for limit in [*self.limits, *([page] if page else [])]:
            limit.spent += cost


class AtWork(CostError):
    """Another run is under way."""


@contextmanager
def only_run():
    """One run at a time on this computer: two would not see what the other
    is about to spend."""
    try:
        lock = acquire(home(), "running the agent", wait=0)
    except BookBusy as exc:
        raise AtWork("The built-in agent is at work already. It does one "
                     "run at a time, so that the limits hold.") from exc
    try:
        yield
    finally:
        lock.release()
