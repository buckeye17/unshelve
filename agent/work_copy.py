"""Books from a network drive are worked on in a copy on this computer: every
page is read and written many times. The finished files go back."""
from __future__ import annotations

import json
import os
import shutil
from itertools import count
from pathlib import Path
from typing import Callable

from agent.book_run import DONE_FILE_NAME
from config import (CACHE_DIR_NAME, PROJECT_FILE_NAME, RESCANS_SUBDIR,
                    images_dir, images_in)
from store.book import CLOCKS_DIFFER, BookError
from store.files import replace_file
from store.journal import JOURNAL_FILE_NAME
from store.lock import LOCK_FILE_NAME

# In a copy: the folder it was made of
_SOURCE_FILE = "source.unshelve.json"

_FIXED_DRIVE = 3


def copies_folder() -> Path:
    return Path(os.environ.get("UNSHELVE_BOOKS")
                or Path.home() / "Unshelve books")


def is_local(folder) -> bool:
    """Whether it is on a disk that is built into this computer."""
    if os.name == "nt":
        import ctypes
        drive = os.path.splitdrive(os.path.abspath(folder))[0]
        if drive.startswith("\\\\"):    # \\\\server\\share
            return False
        return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") \
            == _FIXED_DRIVE
    return os.stat(folder).st_dev == os.stat(Path.home()).st_dev


def bring_over(source: str, progress: Callable[[str], None],
               stopped: Callable[[], bool]) -> Path | None:
    """The folder to work on the book in: its own, or a copy with all its
    scans. What was decided about the book in an earlier copy stays. None
    when it was *stopped* before all scans were there."""
    origin = Path(source)
    if not origin.is_dir():
        raise BookError(f"Folder not found: {origin}")
    if is_local(origin):
        return origin
    folder = _copy_of(origin)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / _SOURCE_FILE
    if not marker.exists():
        replace_file(marker, lambda temp: temp.write_text(
            json.dumps({"source": str(origin)}), encoding="utf-8"))
    scans = images_dir(origin)
    files = images_in(scans) + images_in(scans / RESCANS_SUBDIR)
    if not (folder / PROJECT_FILE_NAME).exists():
        # What is known about it already. The project file comes last: with it
        # the copy counts as complete
        cache = origin / CACHE_DIR_NAME
        files += [f for f in sorted(cache.glob("*"))
                  if f.is_file() and f.name != LOCK_FILE_NAME]
        files += [f for name in (JOURNAL_FILE_NAME, DONE_FILE_NAME,
                                 PROJECT_FILE_NAME)
                  if (f := origin / name).exists()]
    for number, file in enumerate(files, 1):
        if stopped():
            return None
        progress(f"Copying the book: {number} of {len(files)} files")
        _copy(file, folder / ("jpgs" if scans != origin and file.parent == scans
                              else file.parent.relative_to(origin))
              / file.name)
    return folder


def _copy_of(origin: Path) -> Path:
    """Where its copy is, or can be made."""
    for number in count(1):
        folder = copies_folder() / (
            origin.name if number == 1 else f"{origin.name} {number}")
        if not folder.exists() or _made_of(folder) == os.path.normcase(origin):
            return folder


def _made_of(folder: Path) -> str | None:
    source = source_of(folder)
    return source and os.path.normcase(source)


def source_of(folder) -> str | None:
    """The folder that this one is a copy of, if it is one."""
    try:
        return json.loads(
            (Path(folder) / _SOURCE_FILE).read_text("utf-8"))["source"]
    except (OSError, ValueError, KeyError):
        return None


def _copy(file: Path, target: Path) -> None:
    """Unless it is there, or a newer one is, such as a page that the user has
    scanned again. Whole or not at all."""
    if target.exists():
        there, here = target.stat(), file.stat()
        if there.st_size == here.st_size \
                or there.st_mtime > here.st_mtime + CLOCKS_DIFFER:
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    replace_file(target, lambda temp: shutil.copy2(file, temp))


def send_back(files: list[Path], targets: list[Path], replace: bool) -> None:
    """Put the finished *files* beside the original scans. Raises BookError
    where one would replace a file and must not."""
    for file, target in zip(files, targets):
        if target.exists() and not replace:
            raise BookError(
                f"{target} exists already, and was not there when the book "
                f"was added. Move it away and go on. The new file is in "
                f"{file.parent}.")
    for file, target in zip(files, targets):
        replace_file(target, lambda temp: shutil.copyfile(file, temp))
