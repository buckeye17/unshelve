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
                file_path: str | None = None) -> tuple[np.ndarray, dict]:
    """Run one stage on *image*.  Returns (processed_image, tool_result_dict)."""
    from pipeline.registry import get_tool
    tool = get_tool(stage, tool_name)
    augmented_params = dict(params)
    if file_path:
        augmented_params["file_path"] = file_path
    result = tool["compute"](image, augmented_params)
    processed = tool["apply"](image, result)
    return processed, dict(result)


def process_page(
    image: np.ndarray,
    stage_configs: list[dict],
    file_path: str | None = None,
    cache_dir: Path | None = None,
    filename: str | None = None,
) -> dict:
    """Run the full (enabled) pipeline on a single page image.

    Returns a dict of {stage_name: ToolResult} for all processed stages.
    Also writes per-stage cached images to *cache_dir* if provided.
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

        try:
            current, result = apply_stage(current, stage, tool_name, params, file_path)
            transforms[stage] = result
            if cache and filename and stage != "ocr":
                cache.save_image(cache.stage_path(filename, stage), current)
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


# ── Worker function (must be at module level for multiprocessing spawn) ────────

def _worker(args: tuple) -> dict:
    """Top-level worker called by ProcessPoolExecutor."""
    (page_index, image_path, filename, stage_configs, cache_dir_str) = args
    from store.cache import load_image

    cache_dir = Path(cache_dir_str)
    image = load_image(Path(image_path))
    transforms = process_page(
        image, stage_configs,
        file_path=image_path,
        cache_dir=cache_dir,
        filename=filename,
    )
    return {"page_index": page_index, "filename": filename, "transforms": transforms}


# ── Batch runner ───────────────────────────────────────────────────────────────

def process_all(
    project: dict,
    stage_configs: list[dict],
    progress_queue,  # multiprocessing.Queue
    scope: str = "full_pipeline_all_pages",
) -> None:
    """Submit all pages to a ProcessPoolExecutor and report progress via queue."""
    import concurrent.futures

    input_dir = Path(project["input_dir"])
    cache_dir = input_dir / ".unshelve"
    pages = project["pages"]

    args_list = [
        (
            page["index"],
            str(input_dir / page["filename"]),
            page["filename"],
            stage_configs,
            str(cache_dir),
        )
        for page in pages
        if not page.get("is_blank", False)
    ]

    total = len(args_list)
    progress_queue.put({"type": "start", "total": total, "scope": scope})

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

    progress_queue.put({"type": "done"})


def process_stage_all(
    project: dict,
    stage_config: dict,
    progress_queue,
) -> None:
    """Run a single stage on all pages in a background process pool."""
    process_all(project, [stage_config], progress_queue,
                scope="single_stage_all_pages")
