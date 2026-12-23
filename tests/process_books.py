"""Run whole books through the default pipeline without the app.

Gives the same cache as opening each book in the app, but overlaps the parts
that need different hardware: one book at a time on the CPU cores, while the
books already past that point are read on the GPU. Work on local copies: this
writes a .unshelve folder into each book.

    python -m tests.process_books [--pages 1,5,20-30] <book-dir> [<book-dir> ...]

--pages reprocesses only those scans (positions in scan order, from 1); the
passes over the whole book still cover every page.
"""
from __future__ import annotations
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def project_for(book: Path) -> dict:
    from callbacks.project_callbacks import _new_project
    from config import SUPPORTED_EXTENSIONS, images_dir
    images = sorted((f for f in images_dir(book).iterdir()
                     if f.suffix.lower() in SUPPORTED_EXTENSIONS),
                    key=lambda f: f.name)
    return _new_project(str(book), images).to_dict()


def _wanted(spec: str | None, count: int) -> set[int]:
    if not spec:
        return set(range(count))
    out: set[int] = set()
    for part in spec.split(","):
        first, _, last = part.partition("-")
        out |= set(range(int(first) - 1, int(last or first)))
    return out


def cpu_part(book: Path, spec: str | None) -> list[str]:
    """Every page, then uniform margins."""
    from pipeline import runner
    project = project_for(book)
    pages, configs = project["pages"], project["stage_configs"]
    wanted = _wanted(spec, len(pages))
    messages = multiprocessing.Manager().Queue()
    skip = lambda *a, **k: None
    saved = {name: getattr(runner, name) for name in
             ("_detect_blank_pages", "_verify_page_numbers", "_recognise_text")}
    for name in saved:
        setattr(runner, name, skip)
    try:
        runner.process_all(
            {**project, "pages": [p for p in pages if p["index"] in wanted]},
            configs, messages, all_pages=pages)
    finally:
        for name, fn in saved.items():
            setattr(runner, name, fn)
    errors = []
    while not messages.empty():
        message = messages.get()
        if "error" in message["type"]:
            errors.append(str(message))
    return errors


def gpu_part(book: str) -> str:
    """Blank pages and page numbers (cached per page)."""
    from pipeline.book.blank_pages import blank_entries
    from pipeline.book.page_numbers import page_number_entries
    start = time.time()
    pages = project_for(Path(book))["pages"]
    blank_entries(book, pages)
    page_number_entries(book, pages)
    return f"{Path(book).name}: read in {time.time() - start:.0f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages")
    parser.add_argument("books", nargs="+", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=2) as readers:
        reading = []
        for book in args.books:
            start = time.time()
            errors = cpu_part(book, args.pages)
            print(f"{book.name}: processed in {time.time() - start:.0f}s {errors}",
                  flush=True)
            reading.append(readers.submit(gpu_part, str(book)))
        for job in reading:
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
