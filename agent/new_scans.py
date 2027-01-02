"""Pages that the user has scanned again. The new scans are in rescans/, beside
the first ones, or in place of them. For a book that is worked on in a copy,
they may be in either folder; the newer one counts."""
from __future__ import annotations

import shutil
from pathlib import Path

from agent import work_copy
from config import RESCANS_SUBDIR, images_dir, images_in, scan_path
from store.book import (CLOCKS_DIFFER, BookError, is_new_scan, kept_pages,
                        open_book, read_book, scanned_again)
from store.files import replace_file
from store.lock import BookBusy


def where(folder, subdir: str = RESCANS_SUBDIR) -> str:
    """The folder for new scans, as seen from that of the book."""
    return str((images_dir(folder) / subdir).relative_to(folder))


def names_after(project: dict, filename: str) -> list[str]:
    """Two names, without the ending, for scans that were left out after this
    page: the two sides of a leaf. Scans are put in the order of their names.
    None where no name fits in between."""
    names = [page["filename"] for page in project["pages"]]
    after, known = names[names.index(filename) + 1:][:1], {
        Path(name).stem for name in names}
    first = Path(filename)
    found = [f"{first.stem}{letter}" for letter in "abcdefgh"]
    return [name for name in found
            if name not in known and filename < f"{name}{first.suffix}"
            and not (after and after[0] < f"{name}~")][:2]


def folder_of(folder, subdir: str = RESCANS_SUBDIR) -> Path:
    """Where new scans go: the folder that the user has made for them beside
    the original scans, or one in the book's own folder, made now if need
    be."""
    source = work_copy.source_of(folder)
    if source and (there := images_dir(source) / subdir).is_dir():
        return there
    here = images_dir(folder) / subdir
    here.mkdir(exist_ok=True)
    return here


def fetch(folder, names=(), subdir: str = RESCANS_SUBDIR) -> None:
    """Copy what is new beside the original scans: all in *subdir*, and the
    scans of the pages *names*. Without a connection to them, what is here
    counts."""
    source = work_copy.source_of(folder)
    if not source:
        return
    there, here = images_dir(source), images_dir(folder)
    wanted = [(file, here / subdir / file.name)
              for file in images_in(there / subdir)]
    wanted += [(there / name, here / name) for name in names]
    for original, copy in wanted:
        try:
            if copy.exists() and original.stat().st_mtime \
                    <= copy.stat().st_mtime + CLOCKS_DIFFER:
                continue
            copy.parent.mkdir(exist_ok=True)
            replace_file(copy, lambda temp: shutil.copy2(original, temp))
        except OSError:
            pass


def take(folder, flagged: list[str]) -> str:
    """Process every page with a new scan, in the background, without what was
    set by hand for the old one. *flagged* are the pages that the user meant
    to scan again. Returns what was found, for the user. Raises BookError when
    no scan is new."""
    import runtime
    if busy := runtime.running_book():
        raise BookBusy(f"Still processing {Path(busy).name}. Wait for it to "
                       f"finish.")
    before = {page["filename"] for page in read_book(folder)["pages"]}
    fetch(folder, flagged)
    project = open_book(folder)     # adds those that are of no page
    place = {p["filename"]: i for i, p in enumerate(project["pages"], 1)}
    added = [name for name in place if name not in before]
    there = [p["filename"] for p in scanned_again(project)]
    again = [name for name in place if name not in added and (
        name in there or name in flagged and is_new_scan(folder, name))]
    used = {p["filename"] for p in kept_pages(project)
            if not p.get("is_blank")}
    unused = [name for name in again if name not in used]
    again = [name for name in again if name in used]
    if not again and not added:
        raise BookError(" ".join([
            "There is no new scan.", *(_not_used(place[n]) for n in unused),
            f"Save it in the folder {where(folder)} as "
            f"{Path(flagged[0]).stem}."
            if len(flagged) == 1 else f"Save each one in the folder {where(folder)} "
                                      f"under the name of the old one."]))
    runtime.submit_pipeline(folder, only_new=True, also=again)
    says = [f"New scan{'s' * (len(again) > 1)} of {_pages(again, place)}."] \
        if again else []
    others = [name for name in again if name not in flagged]
    if others:
        says.append(f"{_pages(others, place).capitalize()} "
                    f"{'was' if len(others) == 1 else 'were'} not flagged.")
    for name in added:
        says.append(
            f"No page is called {name}, so it was added as page "
            f"{place[name]}. If the name is a typing mistake, leave that page "
            f"out of the book and save the scan again under the right name.")
    return " ".join([*says, *(_not_used(place[name]) for name in unused)])


def _pages(names: list[str], place: dict[str, int]) -> str:
    at = [str(number) for number in sorted(place[name] for name in names)]
    return f"page {at[0]}" if len(at) == 1 else \
        f"pages {', '.join(at[:-1])} and {at[-1]}"


def _not_used(place: int) -> str:
    return (f"Page {place} has a new scan, but is marked as blank or left out "
            f"of the book.")


def in_use(folder, name: str) -> bool:
    """Whether the page was processed with a scan from rescans/."""
    return scan_path(folder, name).parent.name == RESCANS_SUBDIR \
        and not is_new_scan(folder, name)
