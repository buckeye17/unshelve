"""Pipeline runner — single-page and batch execution.

Single-page runs are synchronous (called directly from callbacks).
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


def process_page(
    image: np.ndarray,
    stage_configs: list[dict],
    file_path: str | None = None,
    cache_dir: Path | None = None,
    filename: str | None = None,
    on_stage=None,
    cached_stages: tuple[str, ...] | None = None,
) -> dict:
    """Run the full (enabled) pipeline on a single page image.

    Returns a dict of {stage_name: ToolResult} for all processed stages.
    Also writes per-stage cached images to *cache_dir* if provided;
    *cached_stages* limits which stages' images are written (None = all).
    *on_stage(stage_name)* is called after each stage completes, for
    per-stage batch progress.
    """
    from store.cache import ImageCache

    cache: ImageCache | None = ImageCache(cache_dir) if cache_dir else None
    transforms: dict[str, dict] = {}
    current = image.copy()

    for cfg in stage_configs:
        if not cfg.get("enabled", True):
            continue
        stage = cfg["stage"]
        tool_name = cfg["tool_name"]
        params = cfg.get("params", {})
        manual_params = cfg.get("manual_params") or {}

        prior = {s: r.get("params", {}) for s, r in transforms.items()}
        try:
            if manual_params and stage != "ocr":
                # Project-wide manual values (Settings panel): merge them
                # over the computed result before applying.
                from pipeline.registry import get_tool
                tool = get_tool(stage, tool_name)
                augmented = dict(params)
                if file_path:
                    augmented["file_path"] = file_path
                if prior:
                    augmented["prior_transforms"] = prior
                result = dict(tool["compute"](current, augmented))
                result["params"] = {**result.get("params", {}), **manual_params}
                result["manual_override"] = True
                current = tool["apply"](current, result)
            else:
                current, result = apply_stage(current, stage, tool_name, params,
                                              file_path, prior_transforms=prior)
            transforms[stage] = result
            if cache and filename and stage != "ocr" and \
                    (cached_stages is None or stage in cached_stages):
                cache.save_image(cache.stage_path(filename, stage), current)
            if on_stage:
                on_stage(stage)
        except Exception as exc:
            tb = traceback.format_exc()
            transforms[stage] = {
                "stage": stage, "tool_name": tool_name, "params": {},
                "confidence": None, "warnings": [f"ERROR: {exc}\n{tb}"],
            }

    # Save final processed image
    if cache and filename:
        cache.save_image(cache.processed_path(filename), current)
        cache.save_thumbnail(filename, current)
        cache.save_transforms(filename, transforms)

    return transforms


def reapply_page_with_override(
    input_dir: Path,
    filename: str,
    stage_configs: list[dict],
    stored_transforms: dict,
    override_stage: str,
    override_params: dict | None,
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

    Saves per-stage caches, the processed image and thumbnail, and returns
    the page's updated transforms in store format.
    """
    from pipeline.registry import get_tool
    from store.cache import ImageCache, load_image
    from config import images_dir

    cache = ImageCache(input_dir / ".unshelve")
    file_path = str(images_dir(input_dir) / filename)
    current = load_image(Path(file_path))

    out: dict[str, dict] = dict(stored_transforms or {})
    prior: dict[str, dict] = {}   # params of stages run so far, for compute()
    before_override = True
    for cfg in stage_configs:
        stage = cfg["stage"]
        if stage == override_stage:
            before_override = False
        if not cfg.get("enabled", True) or stage == "ocr":
            continue

        entry = (stored_transforms or {}).get(stage) or {}
        tool_name = cfg["tool_name"]

        if stage == override_stage:
            if override_params is None:
                # Reset to automatic: recompute from the stage config
                tool = get_tool(stage, tool_name)
                augmented = dict(cfg.get("params", {}))
                augmented["file_path"] = file_path
                augmented["prior_transforms"] = prior
                result = tool["compute"](current, augmented)
                tool_name = result.get("tool_name") or tool_name
                manual = False
            else:
                params = {**(entry.get("params") or {}), **override_params}
                result = {"stage": stage, "tool_name": tool_name, "params": params,
                          "confidence": None, "warnings": []}
                manual = True
        elif entry.get("params") and (before_override or entry.get("manual_override")):
            tool_name = entry.get("tool") or tool_name
            result = {"stage": stage, "tool_name": tool_name,
                      "params": entry["params"],
                      "confidence": entry.get("confidence"), "warnings": []}
            manual = bool(entry.get("manual_override"))
        else:
            tool = get_tool(stage, tool_name)
            augmented = dict(cfg.get("params", {}))
            augmented["file_path"] = file_path
            augmented["prior_transforms"] = prior
            result = tool["compute"](current, augmented)
            tool_name = result.get("tool_name") or tool_name
            manual = False

        tool = get_tool(stage, tool_name)
        current = tool["apply"](current, result)
        prior[stage] = result.get("params", {})
        cache.save_image(cache.stage_path(filename, stage), current)
        out[stage] = {
            "tool": tool_name,
            "params": result.get("params", {}),
            "confidence": result.get("confidence"),
            "manual_override": manual,
        }

    cache.save_image(cache.processed_path(filename), current)
    cache.save_thumbnail(filename, current)
    cache.save_transforms(filename, out)
    return out


# ── Worker function (must be at module level for multiprocessing spawn) ────────

def _worker(args: tuple) -> dict:
    """Top-level worker called by ProcessPoolExecutor.

    *progress_queue* is a Manager queue proxy (picklable); each completed
    stage is reported on it so the progress modal can show per-stage bars.
    """
    (page_index, image_path, filename, stage_configs, cache_dir_str,
     progress_queue) = args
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
    )
    return {"page_index": page_index, "filename": filename, "transforms": transforms}


# ── Batch runner ───────────────────────────────────────────────────────────────

def process_all(
    project: dict,
    stage_configs: list[dict],
    progress_queue,  # multiprocessing.Queue
    scope: str = "full_pipeline_all_pages",
    all_pages: list[dict] | None = None,
) -> None:
    """Submit all pages to a ProcessPoolExecutor and report progress via queue.

    *all_pages* is the whole book in scan order; it defaults to the batch's
    own pages but differs when the batch covers a subset (auto-process on
    open).  The page-number verification pass always runs over the whole
    book, reading cached crops, after the per-page work.
    """
    import concurrent.futures
    from config import images_dir

    input_dir = Path(project["input_dir"])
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
        )
        for page in pages
        if not page.get("is_blank", False)
    ]

    total = len(args_list)
    progress_queue.put({"type": "start", "total": total, "scope": scope})

    try:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = {executor.submit(_worker, args): args[0] for args in args_list}
            for future in concurrent.futures.as_completed(futures):
                page_index = futures[future]
                try:
                    result = future.result()
                    progress_queue.put({"type": "page_done", **result})
                except Exception as exc:
                    progress_queue.put({
                        "type": "page_error",
                        "page_index": page_index,
                        "error": str(exc),
                    })

        _normalize_margins(input_dir, all_pages or pages, stage_configs,
                           progress_queue)
        _detect_blank_pages(input_dir, all_pages or pages, progress_queue)
        _verify_page_numbers(input_dir, all_pages or pages, progress_queue)
    finally:
        progress_queue.put({"type": "done"})


# ── Book pass: margin normalisation ────────────────────────────────────────────

def _margin_render_worker(args: tuple) -> dict:
    """Top-level worker (picklable for spawn): re-render one page's
    pipeline tail with normalised margin pads."""
    page_index, filename, input_dir_str, pad_px, stage_configs = args
    from pipeline.book.margins import renormalize_page
    out = renormalize_page(input_dir_str, filename, pad_px, stage_configs)
    return {"index": page_index, **out}


def _normalize_margins(input_dir: Path, pages: list[dict],
                       stage_configs: list[dict], progress_queue) -> None:
    """Book pass: derive the book's page/margin design from every page's
    crop geometry and bring each page's margin pads onto it, re-rendering
    the pipeline tail of the pages whose pads change.

    The design used is also reported (margin_pages message) so the client
    can store it in the margin stage config as ``book_design``: later runs
    and single-page edits then compute normalised pads directly, and this
    pass finds (almost) nothing to re-render.
    """
    import concurrent.futures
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
        if todo:
            done = 0
            args_list = [(index, filename, str(input_dir), pad, stage_configs)
                         for index, filename, pad in todo]
            with concurrent.futures.ProcessPoolExecutor() as executor:
                futures = {executor.submit(_margin_render_worker, args): args
                           for args in args_list}
                for future in concurrent.futures.as_completed(futures):
                    done += 1
                    progress_queue.put({"type": "margin_progress",
                                        "done": done})
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        progress_queue.put({
                            "type": "margin_error",
                            "error": f"{futures[future][1]}: {exc}",
                        })
        progress_queue.put({"type": "margin_pages", "results": results,
                            "design": design})
    except Exception as exc:
        progress_queue.put({"type": "margin_error", "error": str(exc)})


# The page-number OCR runs in its own persistent single-worker process:
# EasyOCR's pre/post-processing holds the GIL for long stretches, and in the
# web server's process that starves the request threads until connections
# drop. The process persists across runs, keeping the (slow to load) reader
# and its CUDA context warm.
_verify_executor = None


def _get_verify_executor():
    global _verify_executor
    if _verify_executor is None:
        import concurrent.futures
        _verify_executor = concurrent.futures.ProcessPoolExecutor(max_workers=1)
    return _verify_executor


def _blank_worker(input_dir_str: str, pages: list[dict],
                  progress_queue=None) -> list[dict]:
    """Top-level worker (picklable for spawn): detect blank pages over the
    raw scans, reporting per-page progress on *progress_queue* if given."""
    from pipeline.book.blank_pages import blank_entries
    progress = None
    if progress_queue is not None:
        progress = lambda k: progress_queue.put(
            {"type": "blank_progress", "done": k})
    return blank_entries(input_dir_str, pages, progress=progress)


def compute_blank_pages(input_dir, pages: list[dict],
                        progress_queue=None) -> list[dict]:
    """Detect (cached) blank pages in the verify worker process; blocks
    until done. See pipeline.book.blank_pages."""
    future = _get_verify_executor().submit(
        _blank_worker, str(input_dir), pages, progress_queue)
    return future.result()


def _detect_blank_pages(input_dir: Path, pages: list[dict], progress_queue) -> None:
    """Book pass: flag pages that look physically blank (cached per page).
    The batch thread blocks on the worker process."""
    try:
        progress_queue.put({"type": "blank_start", "total": len(pages)})
        entries = compute_blank_pages(input_dir, pages, progress_queue)
        progress_queue.put({"type": "blank_pages", "results": entries})
    except Exception as exc:
        progress_queue.put({"type": "blank_error", "error": str(exc)})


def _page_number_worker(input_dir_str: str, pages: list[dict],
                        progress_queue=None) -> list[dict]:
    """Top-level worker (picklable for spawn): detect + validate page
    numbers, reporting per-page progress on *progress_queue* if given."""
    from pipeline.book.page_numbers import page_number_entries
    progress = None
    if progress_queue is not None:
        progress = lambda k: progress_queue.put(
            {"type": "verify_progress", "done": k})
    return page_number_entries(input_dir_str, pages, progress=progress)


def compute_page_numbers(input_dir, pages: list[dict],
                         progress_queue=None) -> list[dict]:
    """Detect (cached) and validate page numbers in the verify worker
    process; blocks until done. See pipeline.book.page_numbers."""
    future = _get_verify_executor().submit(
        _page_number_worker, str(input_dir), pages, progress_queue)
    return future.result()


def _verify_page_numbers(input_dir: Path, pages: list[dict], progress_queue) -> None:
    """Book pass: detect printed page numbers (cached per page) and check the
    sequence's continuity. The batch thread blocks on the worker process."""
    try:
        progress_queue.put({"type": "verify_start", "total": len(pages)})
        entries = compute_page_numbers(input_dir, pages, progress_queue)
        progress_queue.put({"type": "page_numbers", "results": entries})
    except Exception as exc:
        progress_queue.put({"type": "verify_error", "error": str(exc)})
