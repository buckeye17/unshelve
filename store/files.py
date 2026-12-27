"""Replacing a file in one step: a reader, or a crash halfway, never meets half
of it."""
from __future__ import annotations

import os
import time
from pathlib import Path


def replace_file(path: Path, write) -> None:
    """write(temporary path) makes the new file, which then takes the place of
    *path*."""
    temp = path.with_name(path.name + ".tmp")
    write(temp)
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:     # Windows: someone is reading it
            if attempt == 19:
                raise
            time.sleep(0.05)
