"""Global runtime state: background executor and inter-process queues.

Imported by callbacks that submit/poll background work.
"""
from __future__ import annotations
import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Optional

# ── Pipeline background executor ──────────────────────────────────────────────
# Use spawn-safe Manager queue for cross-process communication on Windows
_manager: Optional[multiprocessing.managers.SyncManager] = None
_pipeline_queue: Optional[multiprocessing.Queue] = None
_pipeline_thread: Optional[threading.Thread] = None

def get_pipeline_queue():
    global _manager, _pipeline_queue
    if _pipeline_queue is None:
        _manager = multiprocessing.Manager()
        _pipeline_queue = _manager.Queue()
    return _pipeline_queue


# ── Export background thread pool ─────────────────────────────────────────────
_export_executor = ThreadPoolExecutor(max_workers=1)
_export_result: dict = {}   # {"done": bool, "output_path": str|None, "error": str|None}
_export_lock = threading.Lock()


def submit_export(fn, *args, **kwargs) -> None:
    """Submit an export function to the background thread pool."""
    global _export_result
    with _export_lock:
        _export_result = {"done": False, "output_path": None, "error": None}

    def _run():
        try:
            result = fn(*args, **kwargs)
            with _export_lock:
                _export_result["done"] = True
                if result is not None:
                    _export_result["output_path"] = str(result)
        except Exception as exc:
            with _export_lock:
                _export_result["done"] = True
                _export_result["error"] = str(exc)

    _export_executor.submit(_run)


def poll_export() -> dict:
    """Non-blocking poll of export completion."""
    with _export_lock:
        return dict(_export_result)


# ── Pipeline batch submission ──────────────────────────────────────────────────

def submit_pipeline(project: dict, stage_configs: list[dict],
                    scope: str = "full_pipeline_all_pages") -> None:
    """Submit a pipeline batch run to a background process via thread."""
    q = get_pipeline_queue()
    # Drain old messages
    while not q.empty():
        try:
            q.get_nowait()
        except Exception:
            break

    def _run():
        from pipeline.runner import process_all
        process_all(project, stage_configs, q, scope=scope)

    t = threading.Thread(target=_run, daemon=True)
    t.start()


def submit_stage_batch(project: dict, stage_config: dict) -> None:
    """Submit a single-stage batch run."""
    submit_pipeline(project, [stage_config], scope="single_stage_all_pages")
