"""Which version of unshelve is at work: recorded with every book and page it
processes, so that later improvements can be told from the git history."""
from __future__ import annotations

import subprocess
import tomllib
from datetime import datetime
from functools import lru_cache

from config import BASE_DIR

_PACKAGES = ("agent", "callbacks", "components", "exporters", "pipeline",
             "store")

# What makes the image of a page and reads its text. The rest of the pipeline
# is worked out anew from these whenever a book is opened or exported
_PAGE_CODE = ("config.py", "pipeline", *(
    f":(exclude)pipeline/book/{name}.py" for name in (
        "blocks", "corrections", "layout", "notation", "outline", "page_marks",
        "review", "samples")),
    ":(exclude)pipeline/recipe.py", ":(exclude)pipeline/trial.py")


def current_commit() -> str | None:
    """The commit checked out now, ending in "-dirty" when tracked files have
    uncommitted changes. None outside a git checkout."""
    return (_git("describe", "--always", "--dirty", "--exclude", "*",
                 "--abbrev=12") or "").strip() or None


def commits_since(commit: str) -> list[str] | None:
    """The commits after *commit* (as current_commit names it), newest first:
    each one's message and the files it touches. None when the repository
    doesn't know it."""
    out = _git("log", "--name-only", "--date=short",
               "--format=%x1e%h %ad %s%n%b%x1f",
               f"{commit.removesuffix('-dirty')}..HEAD")
    if out is None:
        return None
    found = []
    for entry in out.split("\x1e")[1:]:
        message, _, files = entry.partition("\x1f")
        lines = [line for line in message.strip().splitlines()
                 if not line.startswith("Co-Authored-By:")]
        found.append("\n".join(lines).strip()
                     + "\n  Files: " + ", ".join(files.split("\n")).strip(", "))
    return found


def makes_pages_anew(commit: str | None) -> bool:
    """Whether the code on disk may make a page differently from *commit* (as
    current_commit names it; None: from before it was recorded). Without a git
    checkout nobody can tell, and it is False."""
    if current_commit() is None:
        return False
    if commit is None or commit.endswith("-dirty"):
        return True
    changed = _git("diff", "--name-only", commit, "--", *_PAGE_CODE)
    return changed is None or bool(changed.strip())


def _git(*args: str) -> str | None:
    """Its output; None when it fails."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=BASE_DIR, capture_output=True, timeout=20,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


@lru_cache(maxsize=1)
def loaded_commit() -> str | None:
    """The commit this process runs. The worker processes ask for it as they
    start (pipeline.runner), because they load the code afresh for every run
    while the web server keeps the code it was started with."""
    return current_commit()


def source_stamp() -> int:
    """Changes whenever a source file of unshelve does. Compared with the
    stamp from when a process started, it says whether that process still runs
    the code on disk."""
    files = list(BASE_DIR.glob("*.py"))
    for package in _PACKAGES:
        files += (BASE_DIR / package).rglob("*.py")
    stamps = []
    for file in files:
        try:
            stamps.append((str(file), file.stat().st_mtime_ns))
        except OSError:     # deleted just now
            continue
    return hash(tuple(sorted(stamps)))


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
