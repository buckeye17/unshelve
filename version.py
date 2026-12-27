"""Which version of unshelve is at work: recorded with every book and page it
processes, so that later improvements can be told from the git history."""
from __future__ import annotations

import subprocess
import tomllib
from datetime import datetime
from functools import lru_cache

from config import BASE_DIR


def current_commit() -> str | None:
    """The commit checked out now, ending in "-dirty" when tracked files have
    uncommitted changes. None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--exclude", "*",
             "--abbrev=12"],
            cwd=BASE_DIR, capture_output=True, text=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


@lru_cache(maxsize=1)
def loaded_commit() -> str | None:
    """The commit this process runs. The worker processes ask for it as they
    start (pipeline.runner), because they load the code afresh for every run
    while the web server keeps the code it was started with."""
    return current_commit()


def app_version() -> str | None:
    try:
        data = tomllib.loads(
            (BASE_DIR / "pyproject.toml").read_text(encoding="utf-8"))
        return data["project"]["version"]
    except (OSError, KeyError, ValueError):
        return None


def run_record() -> dict:
    """What a book keeps about the run that processed it."""
    return {"at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "version": app_version(), "commit": current_commit()}
