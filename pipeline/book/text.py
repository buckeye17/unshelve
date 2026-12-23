"""Text recognition (the OCR stage) over the finished page images.

Unlike the other stages OCR changes no pixels: it reads the processed image,
after the margin pass has settled it, and keeps the result in the page's
``*_ocr.json``, where the exporters look. ImageCache.save_processed deletes
that file whenever the page image is replaced, so stored text always belongs
to the image next to it.
"""
from __future__ import annotations

from pathlib import Path


def ocr_settings(stage_configs: list[dict] | None) -> tuple[str, dict] | None:
    """(tool name, its parameters) for the OCR stage, or None when it is off."""
    from pipeline.registry import get_tool
    cfg = next((c for c in stage_configs or [] if c["stage"] == "ocr"), None)
    if not cfg or not cfg.get("enabled", True):
        return None
    # OCR tools' compute() only fills in parameter defaults
    result = get_tool("ocr", cfg["tool_name"])["compute"](
        None, dict(cfg.get("params") or {}))
    return cfg["tool_name"], result["params"]


def pages_to_read(input_dir: str | Path, pages: list[dict], tool_name: str,
                  params: dict) -> list[dict]:
    """The processed pages without text read by this tool and parameters."""
    from store.cache import ImageCache
    cache = ImageCache(Path(input_dir) / ".unshelve")
    todo = []
    for page in pages:
        if page.get("is_blank") \
                or not cache.processed_path(page["filename"]).exists():
            continue
        ocr = cache.load_ocr(page["filename"])
        if not ocr or ocr.get("tool") != tool_name \
                or ocr.get("params") != params:
            todo.append(page)
    return todo


def read_page(input_dir: str | Path, filename: str, tool_name: str,
              params: dict) -> None:
    """Recognise one processed page and save its text. Raises on failure."""
    from pipeline.registry import get_tool
    from store.cache import ImageCache
    cache = ImageCache(Path(input_dir) / ".unshelve")
    path = cache.processed_path(filename)
    before = path.stat().st_mtime_ns
    result = get_tool("ocr", tool_name)["run_ocr"](
        cache.load_image(path), params)
    if path.stat().st_mtime_ns != before:
        raise RuntimeError("the page was changed while it was being read")
    cache.save_ocr(filename, {"tool": tool_name, "params": params, **result})
