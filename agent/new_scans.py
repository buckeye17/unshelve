"""A page that the user has scanned again, under the name it had before."""
from __future__ import annotations

import shutil
from pathlib import Path

from agent import work_copy
from config import CACHE_DIR_NAME, images_dir
from store.book import BookError
from store.cache import ImageCache
from store.files import replace_file
from store.lock import BookBusy


def take(folder, names: list[str]) -> list[str]:
    """Process those of these pages again whose scan is another one now,
    without what was set by hand for the old one. Their pictures are there when
    it returns; the passes over the whole book and the reading of the text go
    on in the background. Returns the pages. Raises BookError when no scan is
    new."""
    import runtime
    from pipeline import edits
    if busy := runtime.running_book():
        raise BookBusy(f"Still processing {Path(busy).name}. Wait for it to "
                       f"finish.")
    new = [name for name in names if _is_new(Path(folder), name)]
    if not new:
        raise BookError(
            f"There is no new scan. Save it in the folder of the book as "
            f"{names[0]}, in place of the old one." if len(names) == 1 else
            "There is no new scan of these pages. Save each one in the folder "
            "of the book in place of the old one, under the same name.")
    for name in new:
        edits.reset_page(folder, name)
    runtime.submit_pipeline(folder, only_new=True)
    return new


def _is_new(folder: Path, name: str) -> bool:
    """Whether the scan is not the one that was processed. One that was put
    into the folder that this book is a copy of is fetched."""
    scan = images_dir(folder) / name
    if source := work_copy.source_of(folder):
        try:
            original = images_dir(source) / name
            if not scan.exists() or original.stat().st_mtime \
                    > scan.stat().st_mtime + work_copy.CLOCKS_DIFFER:
                replace_file(scan, lambda temp: shutil.copy2(original, temp))
        except OSError:
            pass        # the drive is not there: what is here counts
    cache = ImageCache(folder / CACHE_DIR_NAME)
    try:
        now = scan.stat().st_mtime
        # The pass that looks for blank pages notes which scan it looked at
        seen = (cache.load_blank(name) or {}).get("mtime")
        if seen is not None:
            return abs(now - seen) > work_copy.CLOCKS_DIFFER
        return now > cache.processed_path(name).stat().st_mtime
    except OSError:
        return scan.exists()
