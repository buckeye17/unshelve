"""Compare what several runs of `calibrate` made of the same pages.

    python -m tests.compare_models [--blind KEY] [--lines] <run> <run> ...

Each run is a folder with what one calibration left behind:

    runs/           the books it worked on (from ~/.unshelve/calibration/runs)
    output.txt      what it printed
    costs.jsonl     its calls, from ~/.unshelve/costs.jsonl (may be missing)

Prints the scores by kind of work, then the pages that the runs left in
different states, and with --lines every line of text that a run changed or
raised, next to the transcription. --blind names the runs A, B, C in a random
order, and writes which is which to KEY. Read-only.

A changed line is "good" when every changed letter brings it nearer to the
transcription, "part wrong" when some do not, and "worse" when it ends up
further off. calibrate only nets these out line by line.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from agent.calibrate import (_TRANSCRIBED, TRANSCRIBED, _distance, _plain,
                             _ratio, score_text)
from agent.jobs import KINDS
from pipeline.book.review import shape
from store.book import read_book
from store.issues import text_of, unsettled

# Greek and Hebrew, which the text recognition can't read
_OTHER_SCRIPTS = {"justification-of-god-t-00953.png",
                  "justification-of-god-t-01001.png"}
_RESULT = re.compile(r"^  (.+), (clean|flagged|text|book): (.+), \$[\d.]+$")


class Run:
    def __init__(self, folder: Path) -> None:
        self.name = folder.name
        self.books = {f.name: f for f in sorted((folder / "runs").iterdir())
                      if f.is_dir()}
        self.projects = {name: read_book(f) for name, f in self.books.items()}
        self.verdicts = {}      # (item, kind): the words of calibrate
        for line in (folder / "output.txt").read_text("utf-8").splitlines():
            if match := _RESULT.match(line):
                self.verdicts[match[1], match[2]] = match[3]
        self.calls = defaultdict(list)      # (book, page, kind): costs
        log = folder / "costs.jsonl"
        for line in log.read_text("utf-8").splitlines() if log.exists() else []:
            call = json.loads(line)
            self.calls[call["book"], call["page"], call["job"]].append(
                call["cost"] + call.get("maybe", 0))
        self.did = defaultdict(list)        # (book, page): the journal
        for book, f in self.books.items():
            journal = f / "journal.unshelve.jsonl"
            for line in journal.read_text("utf-8").splitlines() \
                    if journal.exists() else []:
                entry = json.loads(line)
                if "agent" in entry["by"]:
                    for page in entry.get("pages") or [None]:
                        self.did[book, page].append(
                            f"{entry['did']} [{entry.get('why') or ''}]")

    def page(self, book: str, name: str) -> dict:
        return next(p for p in self.projects[book]["pages"]
                    if p["filename"] == name)

    def issues(self, book: str, name: str) -> list[dict]:
        return [i for i in unsettled(self.projects[book])
                if i["page"] == name]

    def state(self, book: str, name: str) -> str:
        """How the page was left, but for its text."""
        page = self.page(book, name)
        form = shape(page)
        return json.dumps([bool(page.get("is_blank")), round(form["turned"], 1),
                           form["crop_box"], sorted(
                               i["kind"] for i in self.issues(book, name)
                               if i["kind"] != "text")])


def _truth(name: str) -> list[str]:
    path = _TRANSCRIBED / "ocr_truth" / f"{Path(name).stem}.txt"
    return [line for line in path.read_text("utf-8").splitlines()
            if line.strip()] if path.exists() else []


def _transcribed(run: Run) -> list[tuple[str, str]]:
    return [(book, page["filename"]) for book in run.books
            if book.startswith(TRANSCRIBED)
            for page in run.projects[book]["pages"] if _truth(page["filename"])]


def _raised(run: Run, book: str, name: str) -> dict[int, str]:
    return {i["line"]: i["text"] if i["text"] is not None else i["read"]
            for i in run.issues(book, name) if i["kind"] == "text"}


def _changes(run: Run, book: str, name: str):
    """(line, as read, as left, as printed or None, quality) of every line
    that the run changed."""
    text = text_of(run.projects[book], name)
    truth = [_plain(line) for line in _truth(name)]
    for at, (was, now) in enumerate(zip(map(_plain, text.raw),
                                        map(_plain, text.lines))):
        if was == now:
            continue
        says = max(truth, key=lambda line: _ratio(was, line), default="")
        if _ratio(was, says) <= 0.8:
            yield at, was, now, None, "not in the transcription"
            continue
        gain = _distance(was, says) - _distance(now, says)
        yield at, was, now, says, "worse" if gain < 0 else \
            "good" if _distance(was, now) == gain else "part wrong"


def scores(run: Run) -> list[str]:
    lines = []
    for kind in KINDS:
        said = Counter(re.split(r" \(|,", words)[0]
                       for (_, k), words in run.verdicts.items()
                       if k == kind and " errors" not in words)
        costs = [sum(calls) for (_, _, k), calls in run.calls.items()
                 if k == kind]
        steps = [len(calls) for (_, _, k), calls in run.calls.items()
                 if k == kind]
        lines.append(f"  {kind:8} " + ", ".join(
            f"{n} {what}" for what, n in said.items()) + (
            f"; {len(costs)} jobs, ${statistics.fmean(costs):.4f} each, "
            f"${max(costs):.4f} at most, {statistics.fmean(steps):.1f} steps"
            if costs else ""))
    unfinished = [f"{item}: {words}" for (item, _), words
                  in run.verdicts.items() if "(" in words]
    lines += [f"  not finished: {one}" for one in unfinished]
    for title, wanted in (("Latin script", False), ("Greek, Hebrew", True)):
        found, quality = Counter(), Counter()
        for book, name in _transcribed(run):
            if (name in _OTHER_SCRIPTS) is not wanted:
                continue
            text = text_of(run.projects[book], name)
            found += score_text(text.raw, text.lines, _truth(name),
                                _raised(run, book, name))
            quality += Counter(c[4] for c in _changes(run, book, name))
        lines.append(f"  text, {title}: " + ", ".join(
            f"{found[what]} {what}" for what in (
                "errors", "corrected", "introduced", "raised rightly",
                "raised wrongly")) + "; lines changed: " + (", ".join(
                    f"{n} {what}" for what, n in quality.items()) or "none"))
    return lines


def differences(runs: dict[str, Run]) -> None:
    """The pages of the test, but the transcribed ones, that the runs did not
    leave in the same state or judged differently."""
    first = next(iter(runs.values()))
    pages = dict.fromkeys(key for run in runs.values() for key in run.did
                          if key[1] and not key[0].startswith(TRANSCRIBED))
    print("\nPAGES THAT DIFFER")
    for book, name in pages:
        states = {label: run.state(book, name) for label, run in runs.items()
                  if book in run.books}
        texts = {tuple(sorted(d for d in run.did[book, name]
                              if "corrected" in d or "line" in d))
                 for run in runs.values()}
        if len(set(states.values())) == 1 and len(texts) == 1:
            continue
        print(f"\n{book}, {name}")
        for label, run in runs.items():
            if book not in run.books:
                continue
            print(f"  {label}: {states[label]}")
            for entry in run.did[book, name]:
                print(f"      {entry}")
            for issue in run.issues(book, name):
                print(f"      raised, {issue['kind']}: {issue['saw']}")
    print("\nTHE WHOLE-BOOK JOB")
    for label, run in runs.items():
        for (book, name), did in run.did.items():
            if name is None:
                print(f"  {label}, {book}: " + "\n      ".join(did))
    if not any(run.did for run in runs.values()):
        print(f"  {first.name}: no journal")


def lines_changed(runs: dict[str, Run]) -> None:
    print("\nLINES CHANGED OR RAISED ON THE TRANSCRIBED PAGES")
    found = defaultdict(lambda: defaultdict(list))
    known = {}
    for label, run in runs.items():
        for book, name in _transcribed(run):
            for at, was, now, says, quality in _changes(run, book, name):
                known[name, at] = was, says
                found[name, at][f"{quality}: {now}"].append(label)
            text = text_of(run.projects[book], name)
            truth = [_plain(line) for line in _truth(name)]
            for at, wants in _raised(run, book, name).items():
                if at is None:
                    continue
                was = _plain(text.raw[at])
                says = max(truth, key=lambda line: _ratio(was, line))
                known.setdefault((name, at), (
                    was, says if _ratio(was, says) > 0.8 else None))
                found[name, at][f"raised: {_plain(wants)}"].append(label)
    for (name, at), answers in sorted(found.items()):
        was, says = known[name, at]
        print(f"\n{name}, line {at + 1}\n  read:    {was}\n"
              f"  printed: {says or '(not in the transcription)'}")
        for answer, labels in answers.items():
            print(f"  {','.join(labels)} {answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--blind", type=Path, metavar="KEY")
    parser.add_argument("--lines", action="store_true")
    asked = parser.parse_args()
    runs = [Run(folder) for folder in asked.runs]
    labels = [run.name for run in runs]
    if asked.blind:
        random.shuffle(runs)
        labels = [chr(ord("A") + i) for i in range(len(runs))]
        asked.blind.write_text("\n".join(
            f"{label}: {run.name}" for label, run in zip(labels, runs)),
            encoding="utf-8")
    named = dict(zip(labels, runs))
    if not asked.blind:         # costs would give the models away
        for label, run in named.items():
            print(f"\n{label}")
            print("\n".join(scores(run)))
    differences(named)
    if asked.lines:
        lines_changed(named)


if __name__ == "__main__":
    main()
