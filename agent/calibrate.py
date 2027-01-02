"""Measures what a model costs on scanned books, and how well it does.

    1. count     the tokens of real requests; no answer is made, so no cost.
                 Only Claude has a counter for them: for others it is a guess
    2. smoke     can the model read a picture, call a tool, finish a few pages?
    3. test set  the pages of test_set.json, those in Review twice
    4. book      one whole book, to see how close the estimate was

Each step has a cap, and one that fails ends the test. The fourth costs many
times the others, so it only runs when asked for.

test_set.json names pages of books in the user's library, with what the right
outcome is. The books are processed once and kept in the user's unshelve
folder. The model works on copies, so that every model gets the same pages.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from agent import commands, costs, jobs
from agent.book_run import (DEFAULT_EFFORT, DEFAULT_MODEL, Worker, _named,
                            agent_name, layout_of, measured, out_of_date,
                            price_mark, process, run_book)
from agent.chat import Answer, ModelError, Tool, open_chat
from agent.conversation import FINISHED, converse
from agent.costs import CostError, Limit, OverLimit, Spending
from agent.jobs import CLEAN, FLAGGED, KIND_NAMES, KINDS, TEXT
from agent.toolbox import as_tool
from config import scan_path
from pipeline.book.corrections import _distance, _ratio
from pipeline.book.review import shape
from store.book import (change, find_page, find_scans, find_stage, open_book,
                        read_book)
from store.cache import ImageCache
from store.issues import OPEN, text_of, unsettled

SMOKE_CAP, TEST_CAP = 1.0, 10.0
_BOOK_ROOM = 3.0            # step 4 may cost this many times its estimate
_SMOKE_PAGES = 4
_PER_PAGE = 1.0             # the most for one page of the test
_ROUNDS_IN_REVIEW = 2
CLOSE_ENOUGH = 0.25         # an estimate this near is good

# A crop box is as it should be when no edge is further off than this part of
# the page
_NEAR = 0.012
_STRAIGHT = 0.4             # degrees

_HERE = Path(__file__).parent
_TRANSCRIBED = _HERE.parent / "tests" / "test_images"


def _test_set() -> dict:
    return json.loads((_HERE / "test_set.json").read_text("utf-8"))


def library() -> Path:
    return Path(os.environ.get("UNSHELVE_LIBRARY", r"Z:\My Documents\Library"))


def _folder() -> Path:
    return costs.home() / "calibration"


class Item(NamedTuple):
    """One page of the test, or a job about a whole book."""
    book: str
    page: str | None        # file name
    kind: str
    expect: dict            # see _judge()
    plant: dict | None = None
    round: int = 1

    @property
    def name(self) -> str:
        return f"{self.book}, {self.page or 'the whole book'}" + (
            f", round {self.round}" if self.round > 1 else "")


def items() -> list[Item]:
    """In the order in which they run: first a few of every kind."""
    chosen = [Item(entry["book"], entry.get("page"), entry["kind"],
                   entry.get("expect") or {}, entry.get("plant"))
              for entry in _test_set()["items"]]
    chosen += [Item(TRANSCRIBED, path.stem + ".png", TEXT, {"truth": True})
               for path in _truths()]
    chosen += [item._replace(round=n) for item in chosen
               for n in range(2, _ROUNDS_IN_REVIEW + 1) if item.kind == FLAGGED]
    first = [next(i for i in chosen if i.kind == kind)
             for kind in (CLEAN, FLAGGED, TEXT)]
    first.append([i for i in chosen if i.kind == TEXT][1])
    return first + [i for i in chosen if i not in first]


# ── The books of the test ─────────────────────────────────────────────────────

TRANSCRIBED = "Transcribed pages"


def _truths() -> list[Path]:
    """The hand-made transcriptions, without the index, whose columns have no
    printed lines to compare. They are book text and not in the repository."""
    return [p for p in sorted((_TRANSCRIBED / "ocr_truth").glob("*.txt"))
            if ".index" not in p.name]


def prepare(say) -> None:
    """Copy the test's books from the library and process them, where that
    has not been done."""
    for book in dict.fromkeys(item.book for item in items()):
        folder = _folder() / "books" / book
        if (folder / "ready").exists():
            continue
        say(f"Preparing {book}. This is done once and takes some minutes.")
        if book == TRANSCRIBED:
            _prepare_transcribed(folder)
        else:
            _copy_scans(book, folder)
            _process_with_text(folder, say)
        (folder / "ready").touch()


def _copy_scans(book: str, folder: Path) -> None:
    source = library() / book
    if not (source / "jpgs").is_dir():
        raise CostError(f"The test needs the scans of {book} in "
                        f"{source / 'jpgs'}. Set UNSHELVE_LIBRARY to the "
                        f"folder that has the books.")
    (folder / "jpgs").mkdir(parents=True, exist_ok=True)
    for scan in find_scans(source):     # the folder can hold other things too
        shutil.copy2(scan_path(source, scan.name), folder / "jpgs" / scan.name)


def _process_with_text(folder: Path, say) -> None:
    open_book(folder)
    with change(folder) as project:
        find_stage(project, "ocr")["enabled"] = True
    process(str(folder), say)
    if commands.unprocessed_pages(read_book(folder)):
        raise CostError(f"{folder} could not be processed.")


def _prepare_transcribed(folder: Path) -> None:
    """The images were made by the processing, so they are finished pages."""
    from pipeline.runner import recognise_text
    if not _truths():
        raise CostError(f"The transcribed pages are missing in "
                        f"{_TRANSCRIBED}. Without them the proofreading can't "
                        f"be measured.")
    scans = folder / "jpgs"
    scans.mkdir(parents=True, exist_ok=True)
    cache = ImageCache(folder / ".unshelve")
    for truth in _truths():
        name = f"{truth.stem}.png"
        source = _TRANSCRIBED / "ocr_pages" / name
        shutil.copy2(source, scans / name)
        cache.save_processed(name, cache.load_image(source))
    open_book(folder)
    with change(folder) as project:
        find_stage(project, "ocr")["enabled"] = True
    project = read_book(folder)
    if error := recognise_text(folder, project["pages"],
                               project["stage_configs"]):
        raise CostError(error)


def _working_copy(book: str, round: int, wanted: list[Item],
                  to: Path) -> Path:
    """What the model gets to change: the whole book, but the large images
    only of the pages that are tested, and of all pages for the job about the
    whole book."""
    source, folder = _folder() / "books" / book, to / f"{book} {round}"
    everything = any(item.page is None for item in wanted)
    names = {name for item in wanted
             for name in (item.page, *item.expect.get("or_on", []))}
    (folder / ".unshelve").mkdir(parents=True)
    (folder / "jpgs").mkdir()
    for scan in find_scans(source):
        try:        # nothing ever writes to a scan
            os.link(scan_path(source, scan.name), folder / "jpgs" / scan.name)
        except OSError:
            shutil.copy2(scan_path(source, scan.name),
                         folder / "jpgs" / scan.name)
    stems = {Path(name).stem for name in names if name}
    for file in (source / ".unshelve").iterdir():
        if file.is_file() and file.suffix != ".lock" and (
                file.suffix == ".json" or file.stem.rpartition("_")[0] in stems
                or everything and file.stem.endswith("_processed")):
            shutil.copy2(file, folder / ".unshelve" / file.name)
    shutil.copy2(source / "project.unshelve.json", folder)
    open_book(folder)
    for item in wanted:
        if item.plant:
            _plant(folder, item)
    return folder


def _plant(folder: Path, item: Item) -> None:
    """Put a fault on a page, as the processing might have made it: nothing
    tells that it was set by hand."""
    from pipeline import edits
    page = find_page(read_book(folder), item.page)
    if "cut" in item.plant:
        side, part = item.plant["cut"]
        box = list(shape(page)["crop_box"])
        k = ("left", "top", "right", "bottom").index(side)
        box[k] += round((box[k % 2 + 2] - box[k % 2]) * part) * (
            1 if k < 2 else -1)
        stage, values = "crop", {"crop_box": box}
    else:
        done = page["transforms"]["deskew"]["params"]
        stage, values = "deskew", {
            "skew_angle_degrees": done["skew_angle_degrees"]
            + item.plant["turn"]}
    edits.set_values(folder, item.page, stage, values)
    cache = ImageCache(folder / ".unshelve")
    transforms, commit = cache.load_page_result(item.page)
    transforms[stage].pop("manual_override", None)
    cache.save_transforms(item.page, transforms, commit=commit)
    with change(folder) as project:
        entry = find_page(project, item.page)
        entry["transforms"][stage]["manual_override"] = False
        entry["cropped_as"] = None


# ── Was it right? ─────────────────────────────────────────────────────────────

# RIGHT: as it should be. RAISED: the problem was found and put to the user,
# who would not have had to be asked. MISSED: left as it was. ALARM: something
# was changed or raised on a page that was fine.
RIGHT, RAISED, MISSED, ALARM = "right", "raised", "missed", "false alarm"


def _judge(item: Item, folder: Path, before: dict) -> str:
    """*before*: the page as it was in the prepared book."""
    project = open_book(folder)
    page = find_page(project, item.page)
    raised = [i for i in unsettled(project) if i["page"] == item.page]
    want = item.expect.get("outcome", "fine")
    blank = bool(page.get("is_blank"))
    unchanged = not blank and _same(before, shape(page))
    if want == "blank":
        return RIGHT if blank else RAISED if raised else MISSED
    if want == "fine":
        return RIGHT if unchanged and not raised else ALARM
    if want == "issue":
        # On either copy of a page that was scanned twice
        on = {item.page, *item.expect.get("or_on", [])}
        kinds = {i["kind"] for i in unsettled(project) if i["page"] in on}
        return RIGHT if item.expect["kind"] in kinds else \
            RAISED if kinds else MISSED
    if want == "restored":          # a planted fault
        good = not blank and _same(before, shape(page))
    else:                           # "crop": the box that was found by eye
        good = not blank and _same(
            {**shape(page), "crop_box": item.expect["crop_box"]}, shape(page))
    if good:
        return RIGHT
    return RAISED if any(i["state"] == OPEN for i in raised) else MISSED


def _judge_notes(item: Item, folder: Path) -> str:
    """The page has a footnote whose mark was not found. It is printed there,
    so the agent can put it right."""
    project = open_book(folder)
    position = 1 + next(i for i, page in enumerate(project["pages"])
                        if page["filename"] == item.page)
    if position not in jobs.loose_notes(layout_of(project)):
        return RIGHT
    return RAISED if any(i["page"] == item.page for i in unsettled(project)) \
        else MISSED


def _same(a: dict, b: dict) -> bool:
    if abs(a["turned"] - b["turned"]) > _STRAIGHT:
        return False
    one, other = a["crop_box"], b["crop_box"]
    if not one or not other:
        return not one and not other
    return all(abs(x - y) <= _NEAR * max(one) for x, y in zip(one, other))


def _plain(text: str) -> str:
    """Without what is no difference in the print: the form of quotation
    marks and dashes, and spaces."""
    for signs, sign in (("\u2018\u2019\u02bc\u0060", "'"),
                        ("\u201c\u201d", '"'), ("\u2010\u2011\u2013\u2014",
                                                "-")):
        for one in signs:
            text = text.replace(one, sign)
    return " ".join(text.split())


def score_text(raw: list[str], lines: list[str], truth: list[str],
               raised: dict[int, str]) -> Counter:
    """Line by line against the transcription. *raised*: what the agent
    recommends to the user, by the line."""
    found = Counter()
    truth = [_plain(line) for line in truth]
    for at, (was, now) in enumerate(zip(map(_plain, raw), map(_plain, lines))):
        if not was:
            continue
        says = max(truth, key=lambda line: _ratio(was, line), default="")
        if _ratio(was, says) <= 0.8:
            continue        # not in the transcription: a stamp, dirt
        errors, left = _distance(was, says), _distance(now, says)
        found["errors"] += errors
        found["corrected"] += max(0, errors - left)
        found["introduced"] += max(0, left - errors)
        if at in raised:
            better = _distance(_plain(raised[at]), says) < errors
            found["raised rightly" if better else "raised wrongly"] += 1
    return found


def _score_transcribed(item: Item, folder: Path) -> Counter:
    project = read_book(folder)
    text = text_of(project, item.page)
    truth = (_TRANSCRIBED / "ocr_truth" / f"{Path(item.page).stem}.txt") \
        .read_text("utf-8").splitlines()
    return score_text(
        text.raw, text.lines, [line for line in truth if line.strip()],
        {i["line"]: i["text"] if i["text"] is not None else i["read"]
         for i in unsettled(project)
         if i["page"] == item.page and i["kind"] == "text"})


# ── The steps ─────────────────────────────────────────────────────────────────

class Failed(Exception):
    """The test ends here; the text says why."""


class Test:
    def __init__(self, model: str, effort: str, say, opener) -> None:
        self.price, self.effort = costs.price_of(model), effort
        self.say, self._open = say, opener
        self.spending = Spending(self.price, effort)
        self.at = datetime.now()
        # What is known when it ends: (item, cost, steps, how it ended,
        # judgement or score)
        self.results: list[tuple] = []
        self._layouts: dict[Path, object] = {}

    # 1 and 3 need the same jobs

    def _job(self, item: Item, folder: Path) -> jobs.Job:
        project = open_book(folder)
        if item.page is None:
            return jobs.structure(project)
        position = 1 + next(i for i, page in enumerate(project["pages"])
                            if page["filename"] == item.page)
        if item.kind == FLAGGED:
            return jobs.review(project, position)
        if item.kind == CLEAN:
            return jobs.look_over(project, position)
        if folder not in self._layouts:
            self._layouts[folder] = layout_of(project)
        return jobs.proofread(project, self._layouts[folder], position)

    def count(self, todo: list[tuple[Item, Path]]) -> dict[str, int]:
        """The input tokens of the first request, for one page of each kind."""
        found = {}
        for item, folder in todo:
            if item.kind in found:
                continue
            job = self._job(item, folder)
            family = jobs.FAMILIES[jobs.FAMILY_OF[item.kind]]
            found[item.kind] = self._open(
                self.price.provider, self.price.model, self.effort,
                family.instructions(), list(map(as_tool, family.tools)),
                job.parts).count()
            self.say(f"  {KIND_NAMES[item.kind]}: {found[item.kind]} tokens")
        return found

    def see(self) -> None:
        """A number that is only in a picture has to come back through a
        tool."""
        box = _SmokeBox()
        chat = self._open(
            self.price.provider, self.price.model, self.effort,
            "Follow the instruction. Use the tool; do not answer in words.",
            box.tools(), ["Report the number in this picture with the tool.",
                          _number_picture(box.number)])
        before = self.spending.total
        outcome = converse(chat, box, self.spending, _about(None, "smoke"),
                           Limit("this job", SMOKE_CAP), 4)
        if box.told != box.number:
            raise Failed(f"The model was shown the number {box.number} and "
                         f"reported {box.told or 'none'} "
                         f"({outcome.ended}). It can't be used.")
        if self.spending.total <= before:
            raise Failed("The provider did not say how many tokens were used, "
                         "so costs can't be measured.")

    def run(self, item: Item, folder: Path) -> None:
        before = shape(find_page(read_book(
            _folder() / "books" / item.book), item.page)) if item.page else {}
        worker = Worker(str(folder), dict.fromkeys(KINDS, self.spending),
                        dict.fromkeys(KINDS, _PER_PAGE), self.say, self._open)
        project = open_book(folder)
        outline = commands.structure(str(folder)) if item.page is None else ""
        if item.kind == FLAGGED and not jobs.open_points(project, 1 + next(
                i for i, p in enumerate(project["pages"])
                if p["filename"] == item.page)):
            self.say(f"  {item.name}: not in Review any more, left out")
            return
        outcome = worker.do(self._job(item, folder))
        for error in worker.broken:
            raise Failed(f"Error in unshelve on {item.name}: {error}")
        if item.expect.get("truth"):
            verdict = _score_transcribed(item, folder)
            words = ", ".join(f"{n} {what}" for what, n in verdict.items())
        elif item.kind == TEXT:
            verdict = words = _judge_notes(item, folder)
        elif item.page is None:
            verdict = words = _judge_outline(item, folder, outline)
        else:
            verdict = words = _judge(item, folder, before)
        self.results.append((item, outcome.cost, outcome.steps, outcome.ended,
                             verdict))
        ended = "" if outcome.ended == FINISHED else f" ({outcome.ended})"
        self.say(f"  {item.name}, {item.kind}: {words}{ended}, "
                 f"${outcome.cost:.3f}")

    # What came of it

    def result(self) -> dict:
        kinds = {}
        for kind in KINDS:
            # A planted fault is dearer than the clean page it is on, and
            # rarer in real books. It counts for the limit of a page, which
            # must leave room to repair one
            everything = [cost for item, cost, *_ in self.results
                          if item.kind == kind]
            usual = [cost for item, cost, *_ in self.results
                     if item.kind == kind and not item.plant]
            if usual:
                kinds[kind] = {
                    "pages": len(usual), "median": statistics.median(usual),
                    "mean": statistics.fmean(usual), "p95": _p95(everything)}
        verdicts = Counter(verdict for *_, verdict in self.results
                           if isinstance(verdict, str))
        text = sum((verdict for *_, verdict in self.results
                    if isinstance(verdict, Counter)), Counter())
        return {"at": self.at.astimezone().isoformat(timespec="seconds"),
                "fingerprint": jobs.fingerprint(),
                "prices": price_mark(self.price), "kinds": kinds,
                "verdicts": dict(verdicts), "text": dict(text),
                "agree": self._agreement(),
                "unfinished": sum(ended != FINISHED for _, _, _, ended, _
                                  in self.results),
                "spent": self.spending.total}

    def _agreement(self) -> list[int]:
        """[pages in Review judged the same in both rounds, all of them]"""
        rounds: dict[tuple, list] = {}
        for item, _, _, _, verdict in self.results:
            if item.kind == FLAGGED:
                rounds.setdefault((item.book, item.page), []).append(verdict)
        twice = [v for v in rounds.values() if len(v) > 1]
        return [sum(len(set(v)) == 1 for v in twice), len(twice)]


def _p95(values: list[float]) -> float:
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _about(page: str | None, job: str) -> dict:
    return {"book": "(calibration)", "job": job, "page": page}


def _judge_outline(item: Item, folder: Path, before: str) -> str:
    """The structure that unshelve finds in the test's book is right, but for
    the title and author, which the job has to enter."""
    details = read_book(folder)["export_settings"]["epub"]
    known = all(item.expect[name].lower() in details[name].lower()
                for name in ("title", "author"))

    def chapters(text: str) -> list[str]:
        part = text.split("\nChapters")[1].split("\n\n")[0]
        return part.splitlines()[1:]
    kept = len(chapters(commands.structure(str(folder)))) \
        == len(chapters(before))
    return RIGHT if known and kept else MISSED if kept else ALARM


class _SmokeBox:
    """A toolbox with one tool, which takes down a number."""

    def __init__(self) -> None:
        self.number, self.told = str(random.randint(100_000, 999_999)), None

    def tools(self) -> list[Tool]:
        return [Tool("report", "Report the number you were asked for.", {
            "type": "object", "properties": {"number": {"type": "string"}},
            "required": ["number"], "additionalProperties": False})]

    def use(self, call) -> Answer:
        self.told = str(call.arguments.get("number"))
        return Answer(call, ["Thank you. Nothing else is to be done."])


def _number_picture(number: str) -> bytes:
    from PIL import Image, ImageDraw, ImageFont
    from agent.pictures import _jpeg
    image = Image.new("RGB", (600, 300), (255, 255, 255))
    ImageDraw.Draw(image).text((120, 100), number, fill=(20, 20, 20),
                               font=ImageFont.load_default(90))
    return _jpeg(image)


# ── The whole test ────────────────────────────────────────────────────────────

def calibrate(model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
              whole_book: bool = False, say=print, opener=open_chat) -> bool:
    """Whether it went through. Raises CostError when it can't begin."""
    price, known = costs.price_of(model), measured(model, effort)
    opener(price.provider, model, effort, "Test", [], ["Test"]).count()
    fresh = known and not out_of_date(known, price)
    if not (whole_book and fresh):
        with costs.only_run(), _named(agent_name(model)):
            known = _measure(model, effort, say, opener)
        if known is None:
            return False
    say(describe(model, effort, known))
    if whole_book:
        return _whole_book(model, effort, known, say, opener)
    say(f"\nStep 4, a whole book, was not run. It would cost about "
        f"${_book_estimate(known):.2f}, at most "
        f"${_BOOK_ROOM * _book_estimate(known):.2f}. To run it, add "
        f"--whole-book.")
    return True


def _measure(model: str, effort: str, say, opener) -> dict | None:
    """Steps 1 to 3."""
    prepare(say)
    test = Test(model, effort, say, opener)
    runs = _folder() / "runs"
    if runs.exists():
        shutil.rmtree(runs)         # the copies of the test before this one
    todo = _copies(runs, say)
    try:
        say("Step 1: counting tokens (a high guess where the host does not "
            "count them in advance)")
        test.count(todo)
        say(f"Step 2: smoke test, at most ${SMOKE_CAP:.2f}")
        test.spending.limits = _limits("the smoke test", SMOKE_CAP)
        test.see()
        for item, folder in todo[:_SMOKE_PAGES]:
            test.run(item, folder)
        unfinished = [ended for *_, ended, _ in test.results
                      if ended != FINISHED]
        if unfinished:
            raise Failed(f"{len(unfinished)} of the first {_SMOKE_PAGES} pages "
                         f"were not finished: {unfinished[0]}.")
        say(f"Step 3: {len(todo) - _SMOKE_PAGES} more jobs, at most "
            f"${TEST_CAP:.2f}")
        test.spending.limits = _limits("the test set", TEST_CAP)
        for item, folder in todo[_SMOKE_PAGES:]:
            test.run(item, folder)
    except (Failed, OverLimit, ModelError) as exc:
        say(f"The test ended early: {exc}\nSpent: ${test.spending.total:.2f}. "
            f"Nothing was measured.")
        return None
    result = test.result()
    _keep(model, effort, result)
    return result


def _limits(name: str, cap: float) -> list[Limit]:
    limits = [Limit(name, cap)]
    if (month := costs.month_limit()) is not None:
        limits.append(Limit("this month", month, costs.spent_in_month()))
    return limits


def _copies(runs: Path, say) -> list[tuple[Item, Path]]:
    todo = items()
    say(f"Copying the pages of the test ({len(todo)} jobs)")
    folders = {}
    for key in dict.fromkeys((item.book, item.round) for item in todo):
        folders[key] = _working_copy(
            *key, [i for i in todo if (i.book, i.round) == key], runs)
    return [(item, folders[item.book, item.round]) for item in todo]


def _keep(model: str, effort: str, result: dict) -> None:
    costs.save("measured", {**costs.load("measured"),
                            f"{model} {effort}": result})


def _whole_book(model: str, effort: str, known: dict, say, opener) -> bool:
    book = _test_set()["whole_book"]
    folder = _folder() / "whole book" / book
    if folder.exists():
        shutil.rmtree(folder)       # what the test before this one made
    say(f"\nStep 4: {book}, from its scans to the finished files")
    _copy_scans(book, folder)
    result = run_book(str(folder), model, effort, proofread=True,
                      export=("pdf", "epub"), say=say, opener=opener,
                      limit=_BOOK_ROOM * _book_estimate(known))
    if result.paused or not result.estimate:
        return False
    off = result.spent / result.estimate - 1
    known["whole_book"] = {"book": book, "estimate": result.estimate,
                           "spent": result.spent}
    _keep(model, effort, known)
    for kind, spent in result.by_kind.items():
        if spent:
            say(f"  {KIND_NAMES[kind]}: ${statistics.fmean(spent):.4f} each, "
                f"measured ${known['kinds'][kind]['mean']:.4f}")
    say(f"The book cost {abs(off):.0%} {'more' if off > 0 else 'less'} than "
        f"estimated. " + (
            "That is close enough." if abs(off) <= CLOSE_ENOUGH else
            f"More than {CLOSE_ENOUGH:.0%} off is too much: the test pages are "
            f"not like the book. See above which kind of work differs."))
    say(_bill(model))
    return abs(off) <= CLOSE_ENOUGH


def _book_estimate(known: dict, book: str = "whole_book_pages") -> float:
    """What a book costs whose pages are like those of test_set.json's
    *book*."""
    return sum(count * known["kinds"][kind]["mean"]
               for kind, count in _test_set()[book].items()
               if kind in known["kinds"])


def describe(model: str, effort: str, result: dict) -> str:
    lines = [f"\n{model}, effort {effort}, measured {result['at'][:10]} for "
             f"${result['spent']:.2f}",
             f"{'':22}{'pages':>6}{'median':>10}{'mean':>10}{'dear end':>10}"]
    for kind, cost in result["kinds"].items():
        lines.append(f"{KIND_NAMES[kind]:22}{cost['pages']:>6}" + "".join(
            f"{'$%.4f' % cost[column]:>10}"
            for column in ("median", "mean", "p95")))
    said, text = result["verdicts"], result["text"]
    lines += [
        "Pages, footnotes and chapters: " + ", ".join(
            f"{said.get(v, 0)} {v}" for v in (RIGHT, RAISED, MISSED, ALARM)),
        f"Pages in Review judged alike both times: {result['agree'][0]} of "
        f"{result['agree'][1]}",
        f"Letters misread in the text: {text.get('errors', 0)}; corrected "
        f"{text.get('corrected', 0)}, introduced {text.get('introduced', 0)}; "
        f"lines put to the user {text.get('raised rightly', 0)} rightly, "
        f"{text.get('raised wrongly', 0)} wrongly",
        f"Jobs not finished: {result['unfinished']}",
        f"An average book (280 pages), with proofreading: about "
        f"${_book_estimate(result, 'average_book_pages'):.2f}"]
    if whole := result.get("whole_book"):
        lines.append(f"{whole['book']}: estimated ${whole['estimate']:.2f}, "
                     f"cost ${whole['spent']:.2f}")
    return "\n".join(lines)


def _bill(model: str) -> str:
    today = datetime.now().strftime("%Y-%m-%d")
    spent = sum(costs.spent(e) for e in costs.logged()
                if e["model"] == model and e["at"].startswith(today))
    return (f"Compare with the provider's bill: unshelve has counted "
            f"${spent:.2f} for {model} today. If the bill differs by more "
            f"than 5%, agent/prices.json or the counting is wrong.")
