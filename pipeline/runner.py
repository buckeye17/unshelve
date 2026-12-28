"""Pipeline runner — single-page and batch execution.

Single-page runs are synchronous (called through pipeline.edits).
Batch runs use a ProcessPoolExecutor; worker functions are module-level for
Windows "spawn" compatibility.
"""
from __future__ import annotations
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import multiprocessing


# ── Single-page helpers ────────────────────────────────────────────────────────

def apply_stage(image: np.ndarray, stage: str, tool_name: str, params: dict,
                file_path: str | None = None,
                prior_transforms: dict | None = None) -> tuple[np.ndarray, dict]:
    """Run one stage on *image*.  Returns (processed_image, tool_result_dict).

    *prior_transforms* maps already-run stage names to their computed params
    (e.g. the margin stage reads the crop stage's text/paper boxes).
    """
    from pipeline.registry import get_tool
    tool = get_tool(stage, tool_name)
    augmented_params = dict(params)
    if file_path:
        augmented_params["file_path"] = file_path
    if prior_transforms:
        augmented_params["prior_transforms"] = prior_transforms
    result = tool["compute"](image, augmented_params)
    processed = tool["apply"](image, result)
    return processed, dict(result)


# Stages that would spoil a cover. Orientation, deskew and scale still run.
_NOT_FOR_COVERS = {"enhance", "margin", "binarize"}


def run_stage(image: np.ndarray, cfg: dict, entry: dict | None = None,
              file_path: str | None = None,
              prior: dict | None = None) -> tuple[np.ndarray, dict]:
    """Run one configured stage on a page, respecting what was chosen for
    that page alone. Returns (processed_image, result dict).

    *entry* is the page's stored entry for the stage (see
    store.project.page_overrides). A manual value is applied as it is; a
    page's own tool is computed with its defaults. Otherwise the book's tool
    runs, with any book-wide manual values (Settings panel) merged in.

    A cover is recognised at the crop stage and left alone by the stages in
    _NOT_FOR_COVERS, unless one was set by hand on that page."""
    from pipeline.book.covers import is_outer_scan, looks_like_cover
    from pipeline.registry import get_tool, page_tool
    entry = entry or {}
    stage, tool_name = cfg["stage"], page_tool(cfg, entry)
    if stage == "crop" and not entry.get("tool_override") \
            and is_outer_scan(file_path) and looks_like_cover(image):
        tool_name = "cover_crop"

    if entry.get("manual_override") and not entry.get("from_settings") \
            and entry.get("params"):
        tool_name = entry.get("tool") or tool_name
        result = {"stage": stage, "tool_name": tool_name,
                  "params": dict(entry["params"]), "confidence": None,
                  "warnings": [], "manual_override": True}
    elif stage in _NOT_FOR_COVERS and not entry.get("tool_override") \
            and ((prior or {}).get("crop") or {}).get("cover"):
        return image, {"stage": stage, "tool_name": tool_name, "params": {},
                       "confidence": None, "warnings": ["Left out: a cover."]}
    else:
        own_tool = tool_name != cfg["tool_name"]
        params = {} if own_tool else dict(cfg.get("params") or {})
        if file_path:
            params["file_path"] = file_path
        if prior:
            params["prior_transforms"] = prior
        result = dict(get_tool(stage, tool_name)["compute"](image, params))
        manual = {} if own_tool else (cfg.get("manual_params") or {})
        if manual and stage != "ocr":
            result["params"] = {**result.get("params", {}), **manual}
            result["manual_override"] = result["from_settings"] = True
    if entry.get("tool_override"):
        # Some tools fall back to another and report its name
        result.update(tool_override=True, tool_name=tool_name)
    return get_tool(stage, tool_name)["apply"](image, result), result


def process_page(
    image: np.ndarray,
    stage_configs: list[dict],
    file_path: str | None = None,
    cache_dir: Path | None = None,
    filename: str | None = None,
    on_stage=None,
    cached_stages: tuple[str, ...] | None = None,
    overrides: dict[str, dict] | None = None,
) -> dict:
    """Run the full (enabled) pipeline on a single page image.

    Returns a dict of {stage_name: ToolResult} for all processed stages.
    Also writes per-stage cached images to *cache_dir* if provided;
    *cached_stages* limits which stages' images are written (None = all).
    *on_stage(stage_name)* is called after each stage completes, for
    per-stage batch progress. *overrides* holds the choices made for this
    page alone (store.project.page_overrides); they win over the book's
    settings, and are kept, marked as not enabled, for stages that are off.
    """
    from store.cache import ImageCache

    cache: ImageCache | None = ImageCache(cache_dir) if cache_dir else None
    transforms: dict[str, dict] = {}
    current = image.copy()

    for cfg in stage_configs:
        if not cfg.get("enabled", True):
            continue
        stage = cfg["stage"]
        entry = (overrides or {}).get(stage)

        prior = {s: r.get("params", {}) for s, r in transforms.items()}
        try:
            current, result = run_stage(current, cfg, entry, file_path, prior)
            transforms[stage] = result
            if cache and filename and stage != "ocr":
                if cached_stages is None or stage in cached_stages:
                    cache.save_image(cache.stage_path(filename, stage), current)
                else:
                    # Left by an earlier edit of this page; now out of date
                    cache.stage_path(filename, stage).unlink(missing_ok=True)
            if on_stage:
                on_stage(stage)
        except Exception as exc:
            tb = traceback.format_exc()
            transforms[stage] = {
                "stage": stage, "tool_name": cfg["tool_name"], "params": {},
                "confidence": None, "warnings": [f"ERROR: {exc}\n{tb}"],
            }

    for stage, entry in (overrides or {}).items():
        if stage not in transforms:
            transforms[stage] = {**entry, "enabled": False}

    # Save final processed image
    if cache and filename:
        from version import loaded_commit
        cache.save_processed(filename, current)
        cache.save_transforms(filename, transforms, commit=loaded_commit())

    return transforms


def reapply_page_with_override(
    input_dir: Path,
    filename: str,
    stage_configs: list[dict],
    stored_transforms: dict,
    override_stage: str,
    override_params: dict | None,
    tool_name: str | None = None,
) -> dict:
    """Re-run the pipeline for one page with manual values for one stage.

    *stored_transforms* is the page's transforms in store format:
    ``{stage: {"tool", "params", "confidence", "manual_override"}}``.

    Stages before *override_stage* replay their stored params unchanged (no
    recompute), the override stage applies its stored params merged with
    *override_params*, and stages after it are recomputed since their input
    image changed — unless they carry a manual override themselves, in which
    case their stored params are replayed too.  OCR never re-runs here (it
    does not alter the image).

    ``override_params=None`` resets the stage to automatic: its values are
    recomputed from the stage config and the manual_override flag cleared.
    *tool_name* switches the stage to that tool, for this page only.

    Saves per-stage caches, the processed image and thumbnail, and returns
    the page's updated transforms in store format.
    """
    from pipeline.book.covers import is_outer_scan
    from pipeline.registry import get_tool, page_tool
    from store.cache import ImageCache, load_image
    from store.project import page_overrides, store_entry
    from config import images_dir

    cache = ImageCache(input_dir / ".unshelve")
    file_path = str(images_dir(input_dir) / filename)
    current = load_image(Path(file_path))

    stored = stored_transforms or {}
    out: dict[str, dict] = {}
    prior: dict[str, dict] = {}   # params of stages run so far, for compute()
    before_override = True
    for cfg in stage_configs:
        stage = cfg["stage"]
        if stage == override_stage:
            before_override = False
        if not cfg.get("enabled", True) or stage == "ocr":
            continue

        entry = dict(stored.get(stage) or {})
        manual = bool(entry.get("manual_override"))

        if stage == override_stage:
            if tool_name:
                entry["tool"] = tool_name
                # On an outer scan the book's own tool is a choice as well:
                # it says that the page is no cover
                entry["tool_override"] = tool_name != cfg["tool_name"] or (
                    stage == "crop" and is_outer_scan(file_path))
            if override_params is None:
                # Reset to automatic: recompute from the stage config
                current, result = run_stage(
                    current, {**cfg, "manual_params": {}},
                    {**entry, "manual_override": False}, file_path, prior)
                out[stage] = store_entry(result)
            else:
                used = page_tool(cfg, entry)
                entry.update(
                    tool=used, confidence=None, manual_override=True,
                    from_settings=False, enabled=True,
                    params={**(entry.get("params") or {}), **override_params})
                current = get_tool(stage, used)["apply"](
                    current, {**entry, "tool_name": used, "stage": stage})
                out[stage] = store_entry(entry)
        elif entry.get("params") and (before_override or manual):
            used = entry.get("tool") or cfg["tool_name"]
            current = get_tool(stage, used)["apply"](
                current, {**entry, "tool_name": used, "stage": stage})
            out[stage] = store_entry({**entry, "tool": used, "enabled": True})
        else:
            current, result = run_stage(current, {**cfg, "manual_params": {}},
                                        entry, file_path, prior)
            out[stage] = store_entry(result)

        prior[stage] = out[stage]["params"]
        cache.save_image(cache.stage_path(filename, stage), current)

    # This page's own choices for stages that are off, for when they are on
    for stage, entry in page_overrides(stored).items():
        if stage not in out:
            out[stage] = {**entry, "enabled": False}

    cache.save_processed(filename, current)
    cache.save_transforms(filename, out)
    return out


def reset_page(input_dir: Path, filename: str,
               stage_configs: list[dict]) -> dict:
    """Process one page again with the book's settings, dropping every choice
    made for it alone. Returns its transforms in store format."""
    from config import images_dir
    from store.cache import ImageCache, load_image
    from store.project import store_transforms

    path = images_dir(input_dir) / filename
    transforms = process_page(
        load_image(path), [c for c in stage_configs if c["stage"] != "ocr"],
        file_path=str(path), cache_dir=Path(input_dir) / ".unshelve",
        filename=filename)
    out = store_transforms(transforms)
    ImageCache(Path(input_dir) / ".unshelve").save_transforms(filename, out)
    return out


def ensure_stage_image(input_dir: Path, filename: str,
                       stage_configs: list[dict], transforms: dict | None,
                       upto: str) -> Path | None:
    """Path of the page's image as it left stage *upto*, recreated from the
    stored values when a batch run did not keep it. None when the stage has
    no stored result (nothing to show)."""
    from config import images_dir
    from pipeline.registry import get_tool
    from store.cache import ImageCache, load_image

    cache = ImageCache(Path(input_dir) / ".unshelve")
    path = cache.stage_path(filename, upto)
    if path.exists():
        return path
    stored = transforms or {}
    if not (stored.get(upto) or {}).get("params"):
        return None
    scan = images_dir(input_dir) / filename
    if not scan.exists():
        return None

    current = load_image(scan)
    for cfg in stage_configs:
        stage = cfg["stage"]
        entry = stored.get(stage) or {}
        if cfg.get("enabled", True) and stage != "ocr" \
                and entry.get("enabled", True) and entry.get("params"):
            tool = get_tool(stage, entry.get("tool") or cfg["tool_name"])
            current = tool["apply"](current, entry)
        if stage == upto:
            break
    cache.save_image(path, current)
    return path


# ── Worker function (must be at module level for multiprocessing spawn) ────────

def _worker(args: tuple) -> dict:
    """Top-level worker called by ProcessPoolExecutor.

    *progress_queue* is a Manager queue proxy (picklable); each completed
    stage is reported on it so the progress modal can show per-stage bars.
    """
    (page_index, image_path, filename, stage_configs, cache_dir_str,
     progress_queue, overrides) = args
    from store.cache import load_image

    def _on_stage(stage: str) -> None:
        if progress_queue is not None:
            try:
                progress_queue.put({"type": "stage_done", "stage": stage,
                                    "page_index": page_index})
            except Exception:
                pass  # progress is best-effort

    cache_dir = Path(cache_dir_str)
    image = load_image(Path(image_path))
    # Batch runs write only the crop stage's image (the page-number pass
    # reads it) plus the processed image and thumbnail. The other stages'
    # full-resolution PNGs are tens of GB per book, which cripples books
    # kept on a network drive; the editor falls back to processed/raw, and
    # step-through or a manual edit recreates a page's stage caches.
    transforms = process_page(
        image, stage_configs,
        file_path=image_path,
        cache_dir=cache_dir,
        filename=filename,
        on_stage=_on_stage,
        cached_stages=("crop",),
        overrides=overrides,
    )
    return {"page_index": page_index, "filename": filename, "transforms": transforms}


# ── Batch runner ───────────────────────────────────────────────────────────────

class RunCancelled(Exception):
    """The user stopped the batch run."""


def _check_cancel(cancel) -> None:
    """*cancel* is an event (a Manager proxy in worker processes) or None."""
    if cancel is not None and cancel.is_set():
        raise RunCancelled()


def _start_page_worker() -> None:
    """Pool initializer for the workers that process pages, one per core.
    Left alone, OpenCV would also start a thread per core in each of them,
    and all those threads waiting for each other made a book take several
    times as long."""
    import cv2
    from version import loaded_commit
    cv2.setNumThreads(1)
    loaded_commit()     # now, while it is the code this worker has loaded
    _background_priority()


def end_with_parent() -> None:
    """End this worker process when the one that started it is gone. Windows
    leaves the workers of a process that was killed (an agent's session that
    ended, a closed console) waiting for work for ever."""
    import multiprocessing
    import os
    import threading
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        parent.join()
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _background_priority() -> None:
    """Pool initializer: run below normal priority. A batch keeps every core
    busy, and at equal priority the web server's answers can take so long
    that the browser gives up on them."""
    import os
    import sys
    end_with_parent()
    try:
        if sys.platform == "win32":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000)
        else:
            os.nice(5)
    except Exception:
        pass    # only a courtesy


def _run_in_pool(worker, args_list: list[tuple], cancel, on_done) -> None:
    """Run *worker* over *args_list* on every core, calling
    on_done(args, future) as each one finishes. When cancelled, the jobs
    already started are still finished and reported, then RunCancelled is
    raised."""
    import concurrent.futures
    with concurrent.futures.ProcessPoolExecutor(
            initializer=_start_page_worker) as executor:
        futures = {executor.submit(worker, args): args for args in args_list}
        for future in concurrent.futures.as_completed(futures):
            if future.cancelled():
                continue
            on_done(futures[future], future)
            if cancel is not None and cancel.is_set():
                for other in futures:
                    other.cancel()      # no effect on those already started
    _check_cancel(cancel)


def process_all(
    project: dict,
    stage_configs: list[dict],
    progress_queue,  # multiprocessing.Queue
    scope: str = "full_pipeline_all_pages",
    all_pages: list[dict] | None = None,
    cancel=None,
) -> None:
    """Submit all pages to a ProcessPoolExecutor and report progress via queue.

    *all_pages* is the whole book in scan order; it defaults to the batch's
    own pages but differs when the batch covers a subset (auto-process on
    open).  The page-number verification pass always runs over the whole
    book, reading cached crops, after the per-page work.

    Setting the event *cancel* stops the run early; the final "done" message
    says so. By then the project file has the results, and after a complete
    run what processed the book. Raises BookBusy while something else is
    changing the book.
    """
    from store.lock import book_lock
    with book_lock(project["input_dir"], "processing the book"):
        _process_all(project, stage_configs, progress_queue, scope,
                     all_pages, cancel)


def _process_all(project: dict, stage_configs: list[dict], progress_queue,
                 scope: str, all_pages: list[dict] | None, cancel) -> None:
    from config import images_dir
    from store.project import page_overrides
    from version import run_record

    input_dir = Path(project["input_dir"])
    record = run_record()       # the workers load the code as it is now
    img_dir = images_dir(input_dir)
    cache_dir = input_dir / ".unshelve"
    pages = project["pages"]

    args_list = [
        (
            page["index"],
            str(img_dir / page["filename"]),
            page["filename"],
            stage_configs,
            str(cache_dir),
            progress_queue,
            page_overrides(page.get("transforms")),
        )
        for page in pages
        if not page.get("is_blank", False)
    ]

    total = len(args_list)
    progress_queue.put({"type": "start", "total": total, "scope": scope})

    def _page_finished(args: tuple, future) -> None:
        try:
            progress_queue.put({"type": "page_done", **future.result()})
        except Exception as exc:
            progress_queue.put({"type": "page_error", "page_index": args[0],
                                "error": str(exc)})

    cancelled = False
    book = all_pages or pages
    try:
        _run_in_pool(_worker, args_list, cancel, _page_finished)
        _normalize_margins(input_dir, book, stage_configs, progress_queue,
                           cancel)
        _detect_blank_pages(input_dir, book, progress_queue, cancel)
        _verify_page_numbers(input_dir, book, progress_queue, cancel)
        _recognise_text(input_dir, book, stage_configs, progress_queue, cancel)
    except RunCancelled:
        cancelled = True
    finally:
        try:
            from store.book import record_run
            record_run(input_dir, None if cancelled else record)
        except Exception as exc:
            progress_queue.put({"type": "save_error", "error": str(exc)})
        progress_queue.put({"type": "done", "cancelled": cancelled})


# ── Book pass: margin normalisation ────────────────────────────────────────────

def _margin_render_worker(args: tuple) -> dict:
    """Top-level worker (picklable for spawn): re-render one page's
    pipeline tail with normalised margin pads."""
    page_index, filename, input_dir_str, pad_px, stage_configs = args
    from pipeline.book.margins import renormalize_page
    out = renormalize_page(input_dir_str, filename, pad_px, stage_configs)
    return {"index": page_index, **out}


def _normalize_margins(input_dir: Path, pages: list[dict],
                       stage_configs: list[dict], progress_queue,
                       cancel=None) -> None:
    """Book pass: derive the book's page/margin design from every page's
    crop geometry and bring each page's margin pads onto it, re-rendering
    the pipeline tail of the pages whose pads change.

    The design used is kept in the margin stage config as ``book_design``,
    on disk and, through the margin_pages message, in the client: later runs
    and single-page edits then compute normalised pads directly, and this
    pass finds (almost) nothing to re-render.
    """
    from pipeline.book.margins import normalization_plan
    from store.cache import ImageCache

    try:
        cache = ImageCache(input_dir / ".unshelve")
        page_tf: list[tuple[dict, dict]] = []
        for page in pages:
            if page.get("is_blank"):
                continue
            tf = cache.load_transforms(page["filename"])
            if tf:
                page_tf.append((page, tf))

        design, todo = normalization_plan(page_tf, stage_configs)
        if design is None:
            progress_queue.put({"type": "margin_pages", "results": [],
                                "design": None})
            return

        progress_queue.put({"type": "margin_start", "total": len(todo)})
        results: list[dict] = []
        done = 0

        def _page_rendered(args: tuple, future) -> None:
            nonlocal done
            done += 1
            progress_queue.put({"type": "margin_progress", "done": done})
            try:
                results.append(future.result())
            except Exception as exc:
                progress_queue.put({"type": "margin_error",
                                    "error": f"{args[1]}: {exc}"})

        try:
            if todo:
                _run_in_pool(
                    _margin_render_worker,
                    [(index, filename, str(input_dir), pad, stage_configs)
                     for index, filename, pad in todo],
                    cancel, _page_rendered)
        finally:    # also when cancelled: these pages did change
            progress_queue.put({"type": "margin_pages", "results": results,
                                "design": design})
            from store.book import set_margin_design
            set_margin_design(input_dir, design)
    except RunCancelled:
        raise
    except Exception as exc:
        progress_queue.put({"type": "margin_error", "error": str(exc)})


# All OCR (page numbers, blank pages, page text) runs in its own persistent
# single-worker process:
# EasyOCR's pre/post-processing holds the GIL for long stretches, and in the
# web server's process that starves the request threads until connections
# drop. The process persists across runs, keeping the (slow to load) reader
# and its CUDA context warm.
_verify_executor = None


def _get_verify_executor():
    global _verify_executor
    if _verify_executor is None:
        import concurrent.futures
        _verify_executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=1, initializer=_background_priority)
    return _verify_executor


def _reporter(progress_queue, message_type: str, cancel):
    """Progress callback for a pass in the verify process: reports the count
    and stops the pass once the run is cancelled."""
    def progress(done: int) -> None:
        if progress_queue is not None:
            progress_queue.put({"type": message_type, "done": done})
        _check_cancel(cancel)
    return progress


def _blank_worker(input_dir_str: str, pages: list[dict],
                  progress_queue=None, cancel=None) -> list[dict]:
    """Top-level worker (picklable for spawn): detect blank pages over the
    raw scans, reporting per-page progress on *progress_queue* if given."""
    from pipeline.book.blank_pages import blank_entries
    return blank_entries(input_dir_str, pages, progress=_reporter(
        progress_queue, "blank_progress", cancel))


def compute_blank_pages(input_dir, pages: list[dict],
                        progress_queue=None, cancel=None) -> list[dict]:
    """Detect (cached) blank pages in the verify worker process; blocks
    until done. See pipeline.book.blank_pages."""
    future = _get_verify_executor().submit(
        _blank_worker, str(input_dir), pages, progress_queue, cancel)
    return future.result()


def _detect_blank_pages(input_dir: Path, pages: list[dict], progress_queue,
                        cancel=None) -> None:
    """Book pass: flag pages that look physically blank (cached per page).
    The batch thread blocks on the worker process."""
    try:
        progress_queue.put({"type": "blank_start", "total": len(pages)})
        entries = compute_blank_pages(input_dir, pages, progress_queue, cancel)
        progress_queue.put({"type": "blank_pages", "results": entries})
    except RunCancelled:
        raise
    except Exception as exc:
        progress_queue.put({"type": "blank_error", "error": str(exc)})


def _page_number_worker(input_dir_str: str, pages: list[dict],
                        progress_queue=None, cancel=None) -> list[dict]:
    """Top-level worker (picklable for spawn): detect + validate page
    numbers, reporting per-page progress on *progress_queue* if given."""
    from pipeline.book.page_numbers import page_number_entries
    return page_number_entries(input_dir_str, pages, progress=_reporter(
        progress_queue, "verify_progress", cancel))


def compute_page_numbers(input_dir, pages: list[dict],
                         progress_queue=None, cancel=None) -> list[dict]:
    """Detect (cached) and validate page numbers in the verify worker
    process; blocks until done. See pipeline.book.page_numbers."""
    future = _get_verify_executor().submit(
        _page_number_worker, str(input_dir), pages, progress_queue, cancel)
    return future.result()


def _verify_page_numbers(input_dir: Path, pages: list[dict], progress_queue,
                         cancel=None) -> None:
    """Book pass: detect printed page numbers (cached per page) and check the
    sequence's continuity. The batch thread blocks on the worker process."""
    try:
        progress_queue.put({"type": "verify_start", "total": len(pages)})
        entries = compute_page_numbers(input_dir, pages, progress_queue, cancel)
        progress_queue.put({"type": "page_numbers", "results": entries})
    except RunCancelled:
        raise
    except Exception as exc:
        progress_queue.put({"type": "verify_error", "error": str(exc)})


# ── Text recognition (the OCR stage) ──────────────────────────────────────────

def _text_worker(input_dir_str: str, filename: str, tool_name: str,
                 params: dict) -> None:
    """Top-level worker (picklable for spawn): read one page's text."""
    from pipeline.book.text import read_page
    read_page(input_dir_str, filename, tool_name, params)


def recognise_text(input_dir, pages: list[dict], stage_configs: list[dict],
                   progress=None, cancel=None) -> str | None:
    """Read the text of every processed page that has none yet, in the verify
    worker process; blocks until done. Does nothing when the OCR stage is off.

    *progress* is called with (pages done, pages to read). Returns None, or a
    message for the user when pages could not be read; those pages are left
    without text. Corrections that don't fit the new text become issues for
    the user."""
    from store.issues import check_texts
    try:
        return _read_texts(input_dir, pages, stage_configs, progress, cancel)
    finally:    # also when cancelled: some pages have new text
        check_texts(input_dir, [page["filename"] for page in pages])


def _read_texts(input_dir, pages: list[dict], stage_configs: list[dict],
                progress, cancel) -> str | None:
    global _verify_executor
    from concurrent.futures.process import BrokenProcessPool
    from pipeline.book.text import ocr_settings, pages_to_read
    from pipeline.stages.tool_spec import OcrUnavailable

    settings = ocr_settings(stage_configs)
    if settings is None:
        return None
    todo = pages_to_read(input_dir, pages, *settings)
    if progress:
        progress(0, len(todo))

    failures: list[str] = []
    for done, page in enumerate(todo, 1):
        _check_cancel(cancel)
        try:
            _get_verify_executor().submit(
                _text_worker, str(input_dir), page["filename"], *settings,
            ).result()
        except OcrUnavailable as exc:
            return str(exc)
        except BrokenProcessPool:
            _verify_executor = None    # the next OCR job starts a new process
            return ("The text recognition process stopped unexpectedly after "
                    f"{done - 1} of {len(todo)} pages.")
        except Exception as exc:
            failures.append(str(exc) or type(exc).__name__)
            if len(failures) == done == 3:
                break   # nothing works, e.g. a language model can't download
        if progress:
            progress(done, len(todo))
    if failures:
        return (f"Text recognition failed on {len(failures)} page(s): "
                f"{failures[0]}")
    return None


def _recognise_text(input_dir: Path, pages: list[dict],
                    stage_configs: list[dict], progress_queue,
                    cancel=None) -> None:
    """Book pass: the OCR stage. Last, because it reads the final images."""
    try:
        error = recognise_text(
            input_dir, pages, stage_configs,
            progress=lambda done, total: progress_queue.put(
                {"type": "text_progress", "done": done, "total": total}),
            cancel=cancel)
    except RunCancelled:
        raise
    except Exception as exc:
        error = f"Text recognition failed: {exc}"
    if error:
        progress_queue.put({"type": "text_error", "error": error})
