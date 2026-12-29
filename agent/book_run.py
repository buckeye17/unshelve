"""The built-in agent takes a whole book through its jobs.

    set up on sample pages -> process -> pages in Review -> a look at every
    other page -> (process again if a crop has changed) -> proofreading ->
    title and chapters -> export

What it does to the book it does with the tools of agent.commands, so the
journal and the issues are the same as with a coding agent. Which pages are
done is kept next to the project file: a run that was paused, or that waits
for the user's answers, goes on where it was.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, NamedTuple

import version
from agent import commands, costs, jobs, second_reading
from agent.chat import ModelError, Tokens, open_chat
from agent.conversation import FINISHED, Outcome, converse
from agent.costs import CostError, Limit, OverLimit, Spending
from agent.jobs import (BOOK, CLEAN, FLAGGED, ISSUES, KIND_NAMES, KINDS,
                        SETUP, TEXT, Job, agent_name)
from agent.toolbox import Toolbox
from pipeline import recipe
from store import lock
from store.book import (find_stage, kept_pages, open_book, read_book,
                        set_setup)
from store.cache import ImageCache
from store.files import replace_file
from store.issues import OPEN, WITH_AGENT, Reading, hand_back, unsettled
from store.issues import second_reading as settle_line
from store.issues import second_reading_of_correction as check_line
from store.journal import entries, record
from store.project import page_overrides

DONE_FILE_NAME = "agent.unshelve.json"

# Used where the user names no model. The first costs about a tenth of Claude
# Sonnet and leaves somewhat more misreadings. It is weakest on the pages in
# Review, which are few, so those get a better one (see "Open-weight models"
# in PLAN_agentic_workflow.md)
DEFAULT_MODEL = "accounts/fireworks/models/glm-5p3-flash"
DEFAULT_FOR_REVIEW = "claude-opus-5-6"
DEFAULT_EFFORT = "medium"

# A limit is this many times what was measured or estimated
_ROOM = 1.5
# The whole-book job is measured on very few books
_ROOM_FOR_BOOK_JOB = 3.0
# A page may always cost this much. With a cheap model the limit would be less
# than a cent, and a page full of Greek or German would never be finished. The
# limit of the run holds all the same
_LEAST_FOR_PAGE = 0.03
# The most for one page while the model has not been measured
_UNMEASURED = 1.0

# How many pages of a book are in Review before anybody has looked: 159 of 2,519
# in the first nine books
_SHARE_IN_REVIEW = 0.06

# A book of fewer scans is not worth setting up: looking at every page costs
# less than that
_LEAST_FOR_SETUP = 24
# What setting up a book takes, as counted on paper: about six steps with a
# picture each. Not measured
_SETUP_TOKENS = Tokens(written=35_000, read=150_000, output=8_000)
# So many pages with the same step changed by hand, or with an issue, may have
# a fault in common that can be cured for the whole book. The agent is asked
# again when there are so many times as many, and then no more
_RECURRING, _MANY_MORE, _MOST_ASKED = 4, 3, 2

# What the limit for all books of a month is called
MONTH = "this month"

# Changed crops change the margins of other pages, which may then be flagged
_MOST_ROUNDS = 3
_SAY_EVERY = 20     # pages


# ── What a model costs, as measured ───────────────────────────────────────────

def measured(model: str, effort: str) -> dict | None:
    """The result of the last calibration (agent.calibrate)."""
    return costs.load("measured").get(f"{model} {effort}")


def out_of_date(result: dict, price: costs.Price) -> str | None:
    """Why the measured costs may no longer be right."""
    changed = [what for what, then, now in (
        ("the instructions, tools or picture sizes", result["fingerprint"],
         jobs.fingerprint()),
        ("the prices", result["prices"], price_mark(price))) if then != now]
    return f"Since this model was measured on {result['at'][:10]}, " \
           f"{' and '.join(changed)} have changed. Calibrate again for a " \
           f"sound estimate." if changed else None


def price_mark(price: costs.Price) -> list:
    return [price.rates, price.long_from, price.long]


class Engine(NamedTuple):
    """The model that does one kind of work."""
    price: costs.Price
    effort: str
    result: dict | None         # what was measured of it

    def __str__(self) -> str:
        return f"{self.price.model}, effort {self.effort}"


def choose(model: str | None, effort: str,
           models: dict[str, tuple[str, str]] | None = None,
           ) -> dict[str, Engine]:
    """The engine for each kind of work: *models* has the (model, effort) of
    those that differ from *model* and *effort*. Without a *model* it is the
    default one, with another for the pages in Review. That one also sets up
    the book, unless *models* says otherwise. Raises CostError for a model
    without a price."""
    models = dict(models or {})
    if model is None:
        model = DEFAULT_MODEL
        models.setdefault(FLAGGED, (DEFAULT_FOR_REVIEW, effort))
    if FLAGGED in models:
        models.setdefault(SETUP, models[FLAGGED])
    chosen = {}
    for kind in KINDS:
        name, how = models.get(kind, (model, effort))
        chosen[kind] = Engine(costs.price_of(name), how, measured(name, how))
    return chosen


def measured_together(engines: dict[str, Engine]) -> dict:
    """What was measured of each kind of work, with the model that does it."""
    return {"kinds": {kind: engine.result["kinds"][kind]
                      for kind, engine in engines.items()
                      if engine.result and kind in engine.result["kinds"]}}


def warnings(engines: dict[str, Engine], work: dict[str, list]) -> list[str]:
    """Why the estimate for *work* may be wrong."""
    found = []
    for kind, engine in engines.items():
        if work.get(kind) and engine.result and (
                warning := out_of_date(engine.result, engine.price)):
            found.append(f"{engine}: {warning}")
    return list(dict.fromkeys(found))


def page_limits(result: dict | None) -> dict[str, float]:
    if not result:
        return dict.fromkeys(KINDS, _UNMEASURED)
    return {kind: max(_LEAST_FOR_PAGE,
                      (_ROOM_FOR_BOOK_JOB if kind == BOOK else _ROOM)
                      * result["kinds"][kind]["p95"])
            if kind in result["kinds"] else _UNMEASURED for kind in KINDS}


def estimate_cost(result: dict | None, work: dict[str, list]) -> float | None:
    """None when a kind of work that is needed has not been measured."""
    needed = {kind: len(pages) for kind, pages in work.items() if pages}
    if not result or set(needed) - set(result["kinds"]):
        return None
    return sum(count * result["kinds"][kind]["mean"]
               for kind, count in needed.items())


def needed_kinds(proofread: bool, epub: bool) -> list[str]:
    return [FLAGGED, CLEAN, *([TEXT] if proofread or epub else []),
            *([BOOK] if epub else [])]


def not_measured(engines: dict[str, Engine], needed: list[str]) -> Engine | None:
    """One that is needed, and that no estimate can be made for."""
    return next((engines[kind] for kind in needed
                 if engines[kind].result is None), None)


def spare_of(estimate: float | None, spent: float) -> float:
    """What is left of the limit of a book that was estimated and begun."""
    return max(0.0, _ROOM * (estimate or 0.0) - spent)


def second_reader(engines: dict[str, Engine]) -> Engine | None:
    """Who reads the lines again that the user would be asked about: the model
    for the pages in Review, unless it is the one that proofreads. It would
    make the same mistakes twice."""
    engine = engines[FLAGGED]
    return engine if engine.price.model != engines[TEXT].price.model else None


def lines_to_read_again(project: dict, done: Done,
                        engines: dict[str, Engine]) -> int:
    reader = second_reader(engines)
    return len(second_reading.waiting(project, done, reader.price.model)) \
        if reader else 0


def cost_of_second(engines: dict[str, Engine], lines: int,
                   pages: int) -> float:
    """*lines* wait for it, and *pages* are still to be proofread."""
    reader = second_reader(engines)
    return second_reading.estimate(reader.price, lines, pages) \
        if reader else 0.0


def cost_of_setup(engines: dict[str, Engine], scans: int) -> float:
    """About what choosing the tools and settings of a book costs."""
    return engines[SETUP].price.cost(_SETUP_TOKENS) \
        if scans >= _LEAST_FOR_SETUP else 0.0


def forecast(scans: int, engines: dict[str, Engine], proofread: bool,
             epub: bool) -> float | None:
    """About what a book of so many scans costs, before it is processed and
    its pages in Review are known. None when it has not been measured."""
    flagged = round(scans * _SHARE_IN_REVIEW)
    # Otherwise only the few pages where a footnote lacks its mark
    read = scans if proofread else 0
    cost = estimate_cost(measured_together(engines), {
        FLAGGED: range(flagged), CLEAN: range(scans - flagged),
        TEXT: range(read), BOOK: [0] if epub else []})
    return None if cost is None else cost + cost_of_setup(engines, scans) \
        + cost_of_second(engines, 0, read)


# ── Following a run ───────────────────────────────────────────────────────────

class Stopped(Exception):
    """The user has stopped the run."""

    def __init__(self) -> None:
        super().__init__("You stopped it.")


class Follow:
    """How somebody follows a run closely, and stops it. The queue
    (agent.queue_worker) has its own; this one does nothing."""

    def progress(self, text: str, spent: float | None = None) -> None:
        """What is being done just now, and what the run has cost so far."""

    def estimated(self, dollars: float | None) -> None:
        """Known once the book is processed."""

    def stopped(self) -> bool:
        return False


# ── What is done ──────────────────────────────────────────────────────────────

_RECIPE = "recipe"      # in Done: the steps that all pages were processed with

class Done:
    """Which pages have been looked over and proofread, each with the state
    of the page that this holds good for."""

    def __init__(self, folder: str) -> None:
        self._path = Path(folder) / DONE_FILE_NAME
        try:
            self._keys = json.loads(self._path.read_text("utf-8"))
        except (FileNotFoundError, ValueError):
            self._keys = {}

    def has(self, kind: str, name: str, key: str) -> bool:
        return self._keys.get(kind, {}).get(name) == key

    def is_empty(self) -> bool:
        """Whether the agent has looked at none of the pages yet."""
        return not set(self._keys) - {_RECIPE}

    def names(self, kind: str) -> dict[str, str]:
        return dict(self._keys.get(kind, {}))

    def add(self, kind: str, name: str, key: str) -> None:
        self._keys.setdefault(kind, {})[name] = key
        replace_file(self._path, lambda temp: temp.write_text(
            json.dumps(self._keys, indent=1), encoding="utf-8"))


def work_left(project: dict, done: Done, proofread: bool, epub: bool,
              layout=None) -> dict[str, list[int]]:
    """The pages that each kind of work is still to be done for. Without
    *proofread* only those are read whose footnotes lack a mark, for an EPUB;
    *layout* is needed to find them."""
    pages = project["pages"]
    flagged = jobs.pages_in_review(project)
    clean = [i for i in jobs.pages_with_print(project) if i not in flagged
             and not done.has(CLEAN, pages[i - 1]["filename"],
                              jobs.look_key(pages[i - 1]))]
    text = []
    if proofread or epub:
        wanted = None if proofread else jobs.loose_notes(layout)
        # A page the user is asked about may change with the answer
        waiting = {i["page"] for i in unsettled(project) if i["kind"] != "text"}
        text = [i for i in jobs.pages_to_proofread(project)
                if (wanted is None or i in wanted)
                and (name := pages[i - 1]["filename"]) not in waiting
                and not done.has(TEXT, name,
                                 jobs.text_key(project, pages[i - 1]))]
    book = [0] if epub and not done.has(BOOK, "", jobs.book_key(project)) \
        else []
    return {FLAGGED: flagged, CLEAN: clean, TEXT: text, BOOK: book}


def layout_of(project: dict):
    """Takes some seconds for a whole book."""
    from pipeline.book.layout import book_layout
    return book_layout(project, _cache(project))


def _cache(project: dict) -> ImageCache:
    return ImageCache(Path(project["input_dir"]) / ".unshelve")


# ── Doing a job ───────────────────────────────────────────────────────────────

class Worker:
    """The agent at work on one book. *spending*: by the kind of work, as each
    can have its own model. Their limits for the run are the same objects, so
    they hold for all of them together."""

    def __init__(self, folder: str, spending: dict[str, Spending],
                 limits: dict[str, float], say: Callable[[str], None],
                 opener=open_chat, follow: Follow = Follow()) -> None:
        self.folder, self.spending, self.limits = folder, spending, limits
        self.say, self._open, self.follow = say, opener, follow
        self.done: dict[str, list[float]] = {kind: [] for kind in KINDS}
        self.broken: list[str] = []

    @property
    def spent(self) -> float:
        return sum({id(s): s.total for s in self.spending.values()}.values())

    def do(self, job: Job) -> Outcome:
        """Raises OverLimit when a limit of the run is reached, ModelError,
        and Stopped."""
        if self.follow.stopped():
            raise Stopped
        with _named(agent_name(self.spending[job.kind].price.model)):
            return self._do(job)

    def _do(self, job: Job) -> Outcome:
        spending = self.spending[job.kind]
        family = jobs.FAMILIES[jobs.FAMILY_OF[job.kind]]
        toolbox = Toolbox(self.folder, family.tools,
                          {job.page} if job.page else None)
        price = spending.price
        chat = self._open(price.provider, price.model, spending.effort,
                          family.instructions(), toolbox.tools(), job.parts)
        project = read_book(self.folder)
        about = {"book": Path(self.folder).name, "job": job.kind,
                 "page": project["pages"][job.page - 1]["filename"]
                 if job.page else None}
        outcome = converse(
            chat, toolbox, spending, about,
            Limit("this page" if job.page else "this job",
                  self.limits[job.kind]),
            jobs.MOST_STEPS[job.kind], job.left)
        self.done[job.kind].append(outcome.cost)
        self.broken += [f"p.{job.page}: {error}" if job.page else error
                        for error in toolbox.broken]
        if outcome.ended == FINISHED:
            return outcome
        if job.kind == SETUP:       # the standard steps will do
            return outcome._replace(text=f"Not finished, as {outcome.ended}.")
        raised = self._put_to_user(job, outcome.ended)
        return outcome._replace(text=f"Not finished, as {outcome.ended}. " + (
            "It is raised as an issue." if raised else
            "What was open about it is settled."))

    def read_again(self, lines: list[second_reading.Line]) \
            -> tuple[dict[second_reading.Line, Reading | None], float]:
        """Have the model for the pages in Review read these lines without
        knowing what the first one made of them. Returns what became of each
        line it has read, and the cost. Raises what do() raises."""
        if self.follow.stopped():
            raise Stopped
        spending = self.spending[FLAGGED]
        price = spending.price
        project = read_book(self.folder)
        chat = self._open(price.provider, price.model, spending.effort,
                          second_reading.INSTRUCTIONS, [],
                          second_reading.parts(project, lines))
        outcome = converse(
            chat, Toolbox(self.folder, ()), spending,
            {"book": Path(self.folder).name, "job": second_reading.DONE,
             "page": None},
            Limit("these lines", second_reading.MOST_FOR_LINES), 1)
        if outcome.ended != FINISHED:
            self.say(f"A second reading of {len(lines)} line(s) did not "
                     f"finish, as {outcome.ended}. They stay as they are.")
            return {}, outcome.cost
        read, became = second_reading.readings(outcome.text), {}
        position = {page["filename"]: i
                    for i, page in enumerate(project["pages"], 1)}
        with _named(agent_name(price.model)):
            for number, line in enumerate(lines, 1):
                if number not in read:
                    continue
                became[line] = now = \
                    check_line(self.folder, line.page, line.at, line.read,
                               read[number]) if line.issue is None else \
                    settle_line(self.folder, line.issue, line.at, read[number])
                if now is None or not now.changed and line.issue is None:
                    continue
                why = "Two models read the same" if now.same else \
                    "The stronger of two models read it so"
                record(self.folder, f"p.{position[line.page]}, line "
                       f"{line.at + 1}: " + (
                           f"corrected to \u201c{now.says}\u201d"
                           if now.changed else "right as it is"),
                       f"{why} (issue #{line.issue})" if line.issue
                       else f"{why}. Corrected before to \u201c{line.read}"
                            f"\u201d", [line.page])
        return became, outcome.cost

    def _put_to_user(self, job: Job, why: str) -> bool:
        """What the agent did not finish is for the user. False when nothing
        was left to do after all."""
        project = open_book(self.folder)
        position = job.page or jobs.pages_with_print(project)[0]
        page = project["pages"][position - 1]
        for issue in unsettled(project):
            if job.kind == FLAGGED and issue["page"] == page["filename"] \
                    and issue["state"] == WITH_AGENT:
                hand_back(self.folder, issue["id"], why)
        if job.kind == FLAGGED and not jobs.open_points(
                open_book(self.folder), position):
            return False
        what = {FLAGGED: "did not finish checking this page",
                CLEAN: "did not finish looking this page over",
                TEXT: "did not finish proofreading this page",
                BOOK: "did not finish checking the title and the chapters of "
                      "the book"}[job.kind]
        try:
            commands._raise(open_book(self.folder), page, "page",
                            f"unshelve's agent {what}: {why}.",
                            "Check the title and the chapters yourself."
                            if job.kind == BOOK else
                            "Check the page yourself.")
        except commands.Refused:
            pass        # there is an issue about this page already
        return True


# ── The whole book ────────────────────────────────────────────────────────────

class Result(NamedTuple):
    spent: float
    estimate: float | None
    by_kind: dict[str, list[float]]     # what each job cost
    paused: str | None                  # why it stopped before the end
    cause: Exception | None = None      # the same, to tell the reasons apart
    files: tuple[str, ...] = ()         # what it exported
    refused: tuple[str, ...] = ()       # why it did not export the others


def run_book(folder: str, model: str | None = None,
             effort: str = DEFAULT_EFFORT, *,
             models: dict[str, tuple[str, str]] | None = None,
             proofread: bool = False, export: tuple[str, ...] = (),
             overwrite: bool = False, limit: float | None = None,
             renew: bool = False, spare: float = 0.0,
             say: Callable[[str], None] = print, opener=open_chat,
             follow: Follow = Follow()) -> Result:
    """*models*: the (model, effort) for kinds of work that are not done with
    *model* and *effort*; see choose() for the defaults.
    *limit*: for this run, in dollars, instead of the one that follows from
    the estimate.
    *spare*: what earlier runs have left of the limit of the book. The few
    pages that are left would otherwise have to do with a few cents.
    *renew*: first process every page again if older code made any of them.
    What was decided about the book stays.
    Raises CostError, Stopped, and what agent.commands raises, before anything
    is spent."""
    engines, epub = choose(model, effort, models), "epub" in export
    needed = needed_kinds(proofread, epub)
    to_set_up = _is_to_be_set_up(folder, renew)
    # Now, not after processing: is there an estimate to come, is there a
    # sign-in, and are the models known?
    used = {str(engines[kind]): engines[kind]
            for kind in (*needed, *([SETUP] if to_set_up else []))}
    if limit is None and (engine := not_measured(engines, needed)):
        raise CostError(
            f"{engine.price.model} has not been measured with effort "
            f"{engine.effort}, so there is no estimate to set a limit by. "
            f"Run calibrate first, or give the most this run may cost "
            f"with --limit.")
    for engine in used.values():
        opener(engine.price.provider, engine.price.model, engine.effort,
               "Test", [], ["Test"]).count()
    result = measured_together(engines)
    names = dict.fromkeys(engine.price.model for engine in used.values())
    with costs.only_run(), _named(agent_name(", ".join(names))):
        # What the work costs is known once the book is processed
        run_limit = Limit("this run", limit if limit is not None else
                          max(spare, _UNMEASURED))
        limits = [run_limit]
        if (month := costs.month_limit()) is not None:
            limits.append(Limit(MONTH, month, costs.spent_in_month()))
        spending = {}
        for kind in (*needed, SETUP):
            engine = engines[kind]
            spending.setdefault(str(engine), Spending(
                engine.price, engine.effort, limits))
        worker = Worker(folder, {kind: spending[str(engines[kind])]
                                 for kind in (*needed, SETUP)},
                        page_limits(result), say, opener, follow)
        done = Done(folder)
        try:
            if to_set_up:
                _set_up(worker, done)
        except (OverLimit, ModelError) as exc:
            say(f"Paused: {exc} Nothing is processed yet.")
            return Result(worker.spent, None, worker.done, str(exc), exc)
        project = _prepare(folder, renew, say, follow, done)
        layout = layout_of(project) if epub and not proofread else None
        work = work_left(project, done, proofread, epub, layout)
        estimate = estimate_cost(result, work)
        lines = lines_to_read_again(project, done, engines) \
            if proofread or epub else 0
        again = cost_of_second(engines, lines, len(work[TEXT]))
        if estimate is not None:
            estimate += again
        begun = worker.spent
        if limit is None and estimate is None:
            raise CostError("Part of this work has not been measured. "
                            "Calibrate again, or give a --limit.")
        say(describe_work(work, engines, estimate, again))
        if estimate is not None:
            estimate += begun
        follow.estimated(estimate)
        # A few lines alone would not have room for a single request
        run_limit.amount = limit if limit is not None else max(
            begun + _ROOM * (estimate - begun), spare,
            begun + second_reading.MOST_FOR_LINES if lines else 0.0)
        for warning in warnings(engines, work):
            say(warning)
        say(f"Limit for this run: ${run_limit.amount:.2f}"
            + (f", of which the setup took ${begun:.2f}" if begun else ""))
        cause, files, refused = None, [], []
        try:
            _pages(worker, done)
            if proofread or epub:
                _texts(worker, done, proofread, epub)
                if reader := second_reader(engines):
                    _second_readings(worker, done, reader.price.model)
            if epub:
                _book(worker, done)
        except (OverLimit, ModelError, Stopped, *commands.EXPECTED) as exc:
            cause = exc             # or the book is in use, say
        for error in worker.broken:
            say(f"Error in unshelve, {error}")
        if cause:
            say(f"Paused: {cause} What is finished is kept, and the next run "
                f"goes on from there.")
        else:
            files, refused = _export(folder, export, overwrite, say, follow)
        spent = worker.spent
        say(f"Spent: ${spent:.2f}"
            + (f", estimated ${estimate:.2f}" if estimate is not None else ""))
        return Result(spent, estimate, worker.done,
                      str(cause) if cause else None, cause, tuple(files),
                      tuple(refused))


def describe_work(work: dict[str, list[int]], engines: dict[str, Engine],
                  estimate: float | None, again: float = 0.0) -> str:
    """Says which model does what where there is more than one. *again*: about
    what the second reading costs."""
    result = measured_together(engines)
    mixed = len({str(engines[kind]) for kind in work if work[kind]}) > 1
    lines = []
    for kind, pages in work.items():
        if not pages:
            continue
        line = f"  {KIND_NAMES[kind]}: {len(pages)}"
        if kind in result["kinds"]:
            each = result["kinds"][kind]["mean"]
            line += f" x ${each:.4f} = ${len(pages) * each:.2f}"
        if mixed:
            line += f"  ({engines[kind]})"
        lines.append(line)
    if again:
        lines.append(f"  second reading of doubtful lines: about "
                     f"${again:.2f}  ({engines[FLAGGED]})")
    if not lines:
        return "Nothing is left to do for the agent."
    return "\n".join(["To do:", *lines, f"Estimate: ${estimate:.2f}"
                      if estimate is not None else "Estimate: none, as this "
                      "has not been measured"])


@contextmanager
def _named(name: str):
    """The name that the journal and the issues give."""
    before, lock.holder_name = lock.holder_name, name
    try:
        yield
    finally:
        lock.holder_name = before


# ── Setting up the book ───────────────────────────────────────────────────────

def _is_to_be_set_up(folder: str, renew: bool) -> bool:
    """Once per book, before it is processed as a whole: when the agent begins
    with it, or when every page is made anew. Not where the user has gone over
    the pages as they are."""
    project = open_book(folder)
    if project["setup"] or len(kept_pages(project)) < _LEAST_FOR_SETUP:
        return False
    if renew and _made_by_older_code(project):
        return True
    return _unfinished(project) and Done(folder).is_empty() \
        and not any(page.get("reviewed") for page in project["pages"])


def _set_up(worker: Worker, done: Done) -> None:
    """Raises OverLimit for the limit of the month, ModelError and Stopped:
    then the next run tries again. If it does not get done for another reason,
    the book is processed as it is, and not set up again."""
    worker.follow.progress("Choosing the tools and settings", worker.spent)
    worker.say("Setting up the book: trying the steps on sample pages")
    if not done.names(_RECIPE):     # what is processed, if anything is
        done.add(_RECIPE, "", _recipe_key(worker.folder))
    try:
        outcome = worker.do(jobs.set_up(open_book(worker.folder)))
        words = f"{_words(outcome)}  (${outcome.cost:.3f})"
    except OverLimit as exc:
        if exc.limit.name == MONTH:
            raise
        words = f"Not finished: {exc}"
    worker.say(f"Setup: {words}")
    worker.follow.progress("Processing the book", worker.spent)
    if not open_book(worker.folder)["setup"]:
        with _named(agent_name(worker.spending[SETUP].price.model)):
            set_setup(worker.folder, [], "The setup did not get done. Steps "
                      "without a reason are as for any book.")


def _recipe_key(folder: str) -> str:
    return jobs._key(recipe.signature(open_book(folder)))


def _process_if_changed(folder: str, say, follow: Follow, done: Done) -> bool:
    """Process every page if the steps are not those that the pages were
    processed with. Known only for books that were set up. A run that was cut
    off here does it again."""
    key = _recipe_key(folder)
    if not done.names(_RECIPE) or done.has(_RECIPE, "", key):
        return False
    say("The steps have been changed for the whole book")
    process(folder, say, follow, every_page=True)
    done.add(_RECIPE, "", key)
    return True


def _prepare(folder: str, renew: bool, say, follow: Follow,
             done: Done) -> dict:
    """The book, processed and with its text read."""
    project = open_book(folder)
    if not find_stage(project, "ocr").get("enabled", True):
        commands.set_step(folder, "ocr", enabled=True, why="The agent reads "
                          "the text, and the files made of the book need it")
    project = open_book(folder)
    old = _made_by_older_code(project)
    if _process_if_changed(folder, say, follow, done):
        old = 0
    elif old and renew:
        say(f"Older code of unshelve made {old} page(s), so every page is "
            f"processed again")
        process(folder, say, follow, every_page=True)
    elif _unfinished(project):
        process(folder, say, follow)
    if old and not renew:
        say(f"Older code of unshelve made {old} page(s). To have the "
            f"improvements since, process every page again first.")
    return open_book(folder)


def _made_by_older_code(project: dict) -> int:
    """How many pages have an image that the present code may make
    differently."""
    cache = _cache(project)
    commits = [page.get("commit") for page in kept_pages(project)
               if not page.get("is_blank")
               and cache.processed_path(page["filename"]).exists()]
    outdated = {commit for commit in set(commits)
                if version.makes_pages_anew(commit)}
    return sum(commit in outdated for commit in commits)


def _unfinished(project: dict) -> bool:
    """Whether an image or a text is missing."""
    cache = _cache(project)
    return any(not cache.processed_path(page["filename"]).exists()
               or not cache.ocr_path(page["filename"]).exists()
               for page in kept_pages(project) if not page.get("is_blank"))


def process(folder: str, say, follow: Follow = Follow(), *,
            every_page: bool = False) -> None:
    commands.process(folder, every_page=every_page)
    say("Processing the book")
    said = _wait(follow)
    say(said)
    if follow.stopped():
        raise Stopped


def _wait(follow: Follow) -> str:
    """Until the processing or export has ended. Who follows the run, or
    Ctrl+C, stops the processing, which keeps the finished pages. An export is
    finished first."""
    import runtime
    try:
        while True:
            running, text = commands.job()
            if not running:
                return text
            follow.progress(text)
            if follow.stopped():
                runtime.cancel_pipeline()
            time.sleep(0.2)
    except KeyboardInterrupt:
        runtime.cancel_pipeline()
        while commands.job()[0]:
            time.sleep(0.2)
        raise


def _pages(worker: Worker, done: Done) -> None:
    rounds = 0
    while rounds < _MOST_ROUNDS:
        before = _shapes(worker.folder)
        if _review(worker, done) or _look_over(worker, done):
            # Another tool or setting for the whole book: begin again with
            # what that makes of the pages. This can't go on for ever, as the
            # agent is asked about a step only so often
            _process_if_changed(worker.folder, worker.say, worker.follow, done)
            continue
        rounds += 1
        # A page that turned out blank changes nothing about the others
        changed = any(before.get(name, key) != key
                      for name, key in _shapes(worker.folder).items())
        if not changed and not _unfinished(open_book(worker.folder)):
            return
        process(worker.folder, worker.say, worker.follow)


def _shapes(folder: str) -> dict[str, str]:
    return {page["filename"]: jobs.look_key(page)
            for page in kept_pages(open_book(folder))
            if not page.get("is_blank")}


def _review(worker: Worker, done: Done) -> bool:
    """Whether the steps were changed for the whole book, which leaves the
    rest for later. The same goes for _look_over."""
    pages = jobs.pages_in_review(open_book(worker.folder))
    for count, position in enumerate(pages, 1):
        _progress(worker, "Checking the pages in Review", count, len(pages))
        project = open_book(worker.folder)
        # An issue about another page may have settled it
        if not jobs.open_points(project, position):
            continue
        outcome = worker.do(jobs.review(project, position))
        _say_outcome(worker, position, outcome)
        _looked_at(worker.folder, done, position)
        if _recurs(worker, done, project, position):
            return True
    return False


def _look_over(worker: Worker, done: Done) -> bool:
    project = open_book(worker.folder)
    pages = work_left(project, done, False, False)[CLEAN]
    for count, position in enumerate(pages, 1):
        _progress(worker, "Looking over the pages", count, len(pages))
        project = open_book(worker.folder)
        outcome = worker.do(jobs.look_over(project, position))
        _say_outcome(worker, position, outcome)
        _looked_at(worker.folder, done, position)
        _say_count(worker, "Looked over", count, len(pages))
        if _recurs(worker, done, project, position):
            return True
    return False


# ── The same fault on several pages ───────────────────────────────────────────

def _recurs(worker: Worker, done: Done, before: dict, position: int) -> bool:
    """After a job about a page: note what it changed there by hand, and once
    the same step was changed on several pages, have it seen to for the whole
    book. *before*: the project as it was before the job. Returns whether the
    steps are others now."""
    page = before["pages"][position - 1]
    name = page["filename"]
    project = open_book(worker.folder)
    then = page_overrides(page.get("transforms"))
    for step, entry in page_overrides(
            project["pages"][position - 1].get("transforms")).items():
        if _by_hand(entry) != _by_hand(then.get(step)):
            done.add(f"changed {step}", name, _by_hand(entry))
    known = {issue["id"] for issue in before["issues"]}
    for issue in project["issues"]:
        if issue["id"] not in known and issue["kind"] == "page":
            done.add(f"changed {ISSUES}", issue["page"], str(issue["id"]))
    return any(_see_to(worker, done, what) for what in (
        *(cfg["stage"] for cfg in project["stage_configs"]
          if not recipe.is_users(cfg)), ISSUES))


def _by_hand(entry: dict | None) -> str:
    return jobs._key([entry["tool"], entry["params"]] if entry else None)


def _see_to(worker: Worker, done: Done, what: str) -> bool:
    project = open_book(worker.folder)
    found = _changed_pages(project, done, what)
    asked = list(map(int, done.names(f"asked {what}")))
    if len(asked) >= _MOST_ASKED or len(found) < max(
            [_RECURRING, *(_MANY_MORE * count for count in asked)]):
        return False
    before = _recipe_key(worker.folder)
    about = ISSUES if what == ISSUES else f"step {what}"
    worker.say(f"{len(found)} pages needed the same "
               + ("kind of issue" if what == ISSUES else f"step, {what}, "
                  "changed by hand") + ": looking for a common cause")
    if not done.names(_RECIPE):
        done.add(_RECIPE, "", before)
    outcome = worker.do(jobs.recurring(project, what, {
        position: _reason(project, position, what) for position in found}))
    done.add(f"asked {what}", str(len(found)), before)
    worker.say(f"Common cause, {about}: {_words(outcome)}  "
               f"(${outcome.cost:.3f})")
    if _recipe_key(worker.folder) == before:
        return False
    if what in _other_steps(project, worker.folder):
        cfg = find_stage(open_book(worker.folder), what)
        with _named(agent_name(worker.spending[SETUP].price.model)):
            for position in found if cfg["enabled"] else ():
                own = page_overrides(project["pages"][position - 1][
                    "transforms"])[what]
                commands.change_step(
                    worker.folder, str(position), what,
                    **({"tool": cfg["tool_name"]} if own["tool_override"]
                       else {"automatic": True}),
                    why="The step has been changed for the whole book")
    return True


def _changed_pages(project: dict, done: Done, what: str) -> list[int]:
    """Where what the agent did still stands, and nobody has changed it."""
    noted, found = done.names(f"changed {what}"), []
    waiting = {str(issue["id"]) for issue in project["issues"]
               if issue["state"] == OPEN}
    for position, page in enumerate(project["pages"], 1):
        key = noted.get(page["filename"])
        if key is None or page.get("is_blank") or page.get("left_out"):
            continue
        entry = None if what == ISSUES else \
            page_overrides(page.get("transforms")).get(what)
        if key in waiting if what == ISSUES else key == _by_hand(entry):
            found.append(position)
    return found


def _reason(project: dict, position: int, what: str) -> str:
    name = project["pages"][position - 1]["filename"]
    if what == ISSUES:
        return " ".join(commands._issue_line(project, issue)
                        for issue in project["issues"]
                        if issue["page"] == name and issue["state"] == OPEN)
    return next((f"{entry['did']}. Why: {entry.get('why', '')}"
                 for entry in reversed(entries(project["input_dir"]))
                 if name in entry.get("pages", [])
                 and f", {what}: " in entry["did"]), "")


def _other_steps(before: dict, folder: str) -> set[str]:
    """The steps that work differently now."""
    now = {row[0]: row for row in recipe.signature(open_book(folder))}
    return {row[0] for row in recipe.signature(before) if now[row[0]] != row}


def _looked_at(folder: str, done: Done, position: int) -> None:
    page = open_book(folder)["pages"][position - 1]
    done.add(CLEAN, page["filename"], jobs.look_key(page))


def _texts(worker: Worker, done: Done, proofread: bool, epub: bool) -> None:
    project = open_book(worker.folder)
    layout = layout_of(project)
    pages = work_left(project, done, proofread, epub, layout)[TEXT]
    for count, position in enumerate(pages, 1):
        _progress(worker, "Proofreading", count, len(pages))
        project = open_book(worker.folder)
        outcome = worker.do(jobs.proofread(project, layout, position))
        _say_outcome(worker, position, outcome)
        page = project["pages"][position - 1]
        done.add(TEXT, page["filename"], jobs.text_key(project, page))
        _say_count(worker, "Proofread", count, len(pages))


def _second_readings(worker: Worker, done: Done, reader: str) -> None:
    project = open_book(worker.folder)
    lines = second_reading.waiting(project, done, reader)
    became: dict[second_reading.Line, Reading | None] = {}
    cost = 0.0
    for start in range(0, len(lines), second_reading.AT_ONCE):
        some = lines[start:start + second_reading.AT_ONCE]
        _progress(worker, "Reading doubtful lines again",
                  start + len(some), len(lines))
        more, spent = worker.read_again(some)
        became.update(more)
        cost += spent
        for line in some:
            # A correction that got no answer is read in the next run. A line
            # the user is asked about is with the user now
            if line.issue is not None or line in more:
                done.add(second_reading.DONE, line.key, line.read)
    if lines:
        settled = [now for now in became.values() if now]
        same = sum(now.same for now in settled)
        worker.say(f"Second reading: {len(lines)} doubtful lines, {same} read "
                   f"the same twice, {len(settled) - same} as the stronger "
                   f"model read them, {len(lines) - len(settled)} not settled  "
                   f"(${cost:.3f})")


def _book(worker: Worker, done: Done) -> None:
    project = open_book(worker.folder)
    if done.has(BOOK, "", jobs.book_key(project)):
        return
    worker.follow.progress("Checking the title and the chapters", worker.spent)
    outcome = worker.do(jobs.structure(project))
    worker.say(f"Title and chapters: {_words(outcome)}  "
               f"(${outcome.cost:.3f})")
    done.add(BOOK, "", jobs.book_key(project))


def _words(outcome: Outcome) -> str:
    return " ".join(outcome.text.split())


def _say_outcome(worker: Worker, position: int, outcome: Outcome) -> None:
    words = _words(outcome)
    if words.lower().strip(".! ") != "fine":
        worker.say(f"p.{position}: {words}  (${outcome.cost:.3f})")


def _progress(worker: Worker, what: str, count: int, total: int) -> None:
    worker.follow.progress(f"{what}: {count} of {total}", worker.spent)


def _say_count(worker: Worker, what: str, count: int, total: int) -> None:
    if count % _SAY_EVERY == 0 or count == total:
        worker.say(f"{what}: {count} of {total} pages, "
                   f"${worker.spent:.2f} spent so far")


def _export(folder: str, formats, overwrite: bool, say, follow: Follow,
            ) -> tuple[list[str], list[str]]:
    """The files it wrote, and why it did not write the others."""
    import runtime
    files, refused = [], []
    for format in formats:
        try:
            commands.export(folder, format, overwrite=overwrite)
        except commands.EXPECTED as exc:
            say(str(exc))
            refused.append(str(exc))
            continue
        said = _wait(follow)
        say(said)
        path = runtime.poll_export().get("output_path")
        (files if path else refused).append(path or said)
    return files, refused
