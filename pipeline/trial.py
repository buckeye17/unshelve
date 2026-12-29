"""Trying how pages would come out, without changing anything.

The pages go through the steps in memory: nothing is written, neither to the
book nor to its cache. What is chosen for a page alone counts as in a real run,
but not at the step being tried, or that page would show no difference.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# Below this many grey levels a difference between two versions is not seen
_SEEN = 40
# A difference is looked for in patches of this size, in pixels
_PATCH = 41
_CLOSE = (760, 560)         # of a close-up, in pixels of the finished page


class Version(NamedTuple):
    """How a page comes out with one recipe."""
    values: dict[str, dict]     # step -> the values it worked with
    failed: list[str]           # what went wrong
    crop_box: list | None
    uncropped: np.ndarray | None    # what the crop step got
    finished: np.ndarray


class Tried(NamedTuple):
    """What a trial shows of a page. The pictures are reduced to what was
    asked for; *scale* is that of the uncropped one."""
    filename: str
    now: Version
    trial: Version | None
    scale: float
    changed: float              # share of the finished page that differs, or
                                # 1.0 where the pages have not the same size
    close: tuple[np.ndarray, np.ndarray] | None     # the greatest difference


def run(project: dict, pages: list[dict], size: tuple[int, int],
        trial: dict | None = None, step: str | None = None) -> list[Tried]:
    """Each of *pages* as the book's recipe makes it, and as it would be with
    *trial* as the settings of *step* (an entry of stage_configs). *size* is
    the most a picture may measure. Raises what a worker raises."""
    from pipeline.runner import _run_in_pool
    done: dict[str, Tried] = {}

    def finished(args: tuple, future) -> None:
        done[args[1]["filename"]] = future.result()
    configs = [c for c in project["stage_configs"] if c["stage"] != "ocr"]
    _run_in_pool(_worker, [
        (project["input_dir"], {"filename": p["filename"],
                                "transforms": p.get("transforms")},
         configs, trial, step, size) for p in pages], None, finished)
    return [done[p["filename"]] for p in pages]


def _worker(args: tuple) -> Tried:
    from config import images_dir
    from store.cache import load_image
    from store.project import page_overrides
    input_dir, page, configs, trial, step, size = args
    path = images_dir(Path(input_dir)) / page["filename"]
    overrides = page_overrides(page["transforms"])
    overrides.pop(step, None)
    at = next((i for i, c in enumerate(configs) if c["stage"] == step), 0)
    start = _State(load_image(path))
    _go_on(start, configs[:at], overrides, str(path))
    now = _go_on(start.copy(), configs[at:], overrides, str(path)).version()
    other = None
    if trial is not None:
        other = _go_on(start.copy(), [trial, *configs[at + 1:]], overrides,
                       str(path)).version()
    changed, close = _compare(now.finished, other.finished) if other \
        else (0.0, None)
    scale = 1.0 if now.uncropped is None else _scale(now.uncropped, size)
    return Tried(page["filename"], _reduced(now, size),
                 other and _reduced(other, size), scale, changed, close)


class _State:
    def __init__(self, image: np.ndarray) -> None:
        self.image, self.uncropped = image, None
        self.values: dict[str, dict] = {}
        self.failed: list[str] = []

    def copy(self) -> "_State":
        new = _State(self.image)
        new.uncropped = self.uncropped
        new.values, new.failed = dict(self.values), list(self.failed)
        return new

    def version(self) -> Version:
        return Version(self.values, self.failed,
                       (self.values.get("crop") or {}).get("crop_box"),
                       self.uncropped, self.image)


def _go_on(state: _State, configs: list[dict], overrides: dict,
           path: str) -> _State:
    """As runner.process_page does it."""
    from pipeline.runner import run_stage
    for cfg in configs:
        if not cfg.get("enabled", True):
            continue
        stage = cfg["stage"]
        if stage == "crop":
            state.uncropped = state.image
        try:
            state.image, result = run_stage(
                state.image, cfg, overrides.get(stage), path,
                dict(state.values))
            state.values[stage] = result.get("params") or {}
        except Exception as exc:
            state.failed.append(f"{stage}: {type(exc).__name__}: {exc}")
            state.values[stage] = {}
    return state


def _compare(now: np.ndarray, trial: np.ndarray,
             ) -> tuple[float, tuple[np.ndarray, np.ndarray] | None]:
    if now.shape[:2] != trial.shape[:2]:
        return 1.0, None
    apart = cv2.absdiff(_gray(now), _gray(trial))
    seen = (apart > _SEEN).astype(np.float32)
    if not seen.any():
        return 0.0, None
    much = cv2.blur(seen, (_PATCH, _PATCH))
    y, x = np.unravel_index(int(much.argmax()), much.shape)
    h, w = seen.shape
    left = int(np.clip(x - _CLOSE[0] // 2, 0, max(0, w - _CLOSE[0])))
    top = int(np.clip(y - _CLOSE[1] // 2, 0, max(0, h - _CLOSE[1])))
    part = np.s_[top:top + _CLOSE[1], left:left + _CLOSE[0]]
    return float(seen.mean()), (now[part].copy(), trial[part].copy())


def _gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image,
                                                      cv2.COLOR_RGB2GRAY)


def _scale(image: np.ndarray, size: tuple[int, int]) -> float:
    h, w = image.shape[:2]
    return min(1.0, size[0] / w, size[1] / h)


def _reduced(version: Version, size: tuple[int, int]) -> Version:
    def reduce(image: np.ndarray | None) -> np.ndarray | None:
        if image is None:
            return None
        scale = _scale(image, size)
        return image.copy() if scale == 1.0 else cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return version._replace(uncropped=reduce(version.uncropped),
                            finished=reduce(version.finished))
