"""Run `calibrate` for several models at the same time. COSTS REAL MONEY.

    python -m tests.calibrate_models <round> <model>[:<effort>]=<cap> ...

<cap> is the most that this run may cost, in dollars: the sum of the caps can't
be exceeded. The books of the test have to be prepared already, by an earlier
`calibrate`.

One unshelve folder has one run at a time, so that its limits hold. Here every
run gets a folder of its own, with its cap as the limit per month and a link to
the prepared books, which a run only reads. What a run made goes to
~/.unshelve/kept runs/<model> <effort> <round>, for tests/compare_models.py.
Its calls go into the log of the user's own unshelve folder, and its measured
costs too.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from agent import costs

_ROOT = Path(__file__).parent.parent
_HOME = costs.home()
_KEPT, _WORK = _HOME / "kept runs", _HOME / "at work"
_shared = Lock()


def run(round: str, model: str, effort: str, cap: float) -> str:
    name = f"{model.rpartition('/')[2]} {effort} {round}"
    home, kept = _WORK / name, _KEPT / name
    if home.exists() or kept.exists():
        return f"{name}: there is such a run already, nothing was done"
    (home / "calibration").mkdir(parents=True)
    (home / "settings.json").write_text(json.dumps({"month_limit": cap}))
    link = home / "calibration" / "books"
    _link(link, _HOME / "calibration" / "books")
    began = time.monotonic()
    try:
        with open(home / "output.txt", "w", encoding="utf-8") as out:
            code = subprocess.run(
                [sys.executable, "cli.py", "calibrate", "--model", model,
                 "--effort", effort], cwd=_ROOT, stdout=out,
                stderr=subprocess.STDOUT, env={
                    **os.environ, "UNSHELVE_HOME": str(home),
                    "PYTHONIOENCODING": "utf-8"}).returncode
    finally:
        os.rmdir(link) if os.name == "nt" else link.unlink()  # not the books
        spent = _hand_over(home)
    kept.mkdir(parents=True)
    for part in (home / "calibration" / "runs", home / "output.txt",
                 home / "costs.jsonl"):
        if part.exists():
            shutil.move(part, kept / part.name)
    shutil.rmtree(home)
    last = (kept / "output.txt").read_text("utf-8").strip().splitlines()[-9:]
    return "\n".join([
        f"== {name}: {'done' if code == 0 else 'ENDED EARLY'} after "
        f"{(time.monotonic() - began) / 60:.0f} min, ${spent:.3f}", *last])


def _link(link: Path, books: Path) -> None:
    if not books.is_dir():
        raise SystemExit(f"{books} is missing. Run calibrate once by itself.")
    if os.name == "nt":     # a junction needs no special rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(books)],
                       check=True, stdout=subprocess.DEVNULL)
    else:
        link.symlink_to(books)


def _hand_over(home: Path) -> float:
    """The calls and measured costs of a run, to the user's own folder."""
    log, measured = home / "costs.jsonl", home / "measured.json"
    text = log.read_text("utf-8") if log.exists() else ""
    with _shared:
        with open(costs.log_file(), "a", encoding="utf-8") as fh:
            fh.write(text)
        if measured.exists():
            costs.save("measured", {**costs.load("measured"),
                                    **json.loads(measured.read_text("utf-8"))})
    return sum(costs.spent(json.loads(line)) for line in text.splitlines())


def main() -> None:
    round, *asked = sys.argv[1:]
    runs = []
    for one in asked:
        engine, _, cap = one.rpartition("=")
        model, _, effort = engine.partition(":")
        costs.price_of(model)
        runs.append((round, model, effort or "medium", float(cap)))
    print(f"{len(runs)} runs, at most ${sum(r[-1] for r in runs):.2f} "
          f"together", flush=True)
    with costs.only_run(), ThreadPoolExecutor(len(runs)) as pool:
        for done in as_completed([pool.submit(run, *r) for r in runs]):
            print(done.result(), flush=True)


if __name__ == "__main__":
    main()
