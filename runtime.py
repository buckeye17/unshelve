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
# {"done": bool, "output_path", "error", "warning", "progress": str|None}
_export_result: dict = {}
_export_lock = threading.Lock()


def submit_export(fn, *args, **kwargs) -> None:
    """Submit an export function, returning an exporters.types.ExportResult,
    to the background thread pool."""
    global _export_result
    with _export_lock:
        _export_result = {"done": False, "output_path": None, "error": None,
                          "warning": None, "progress": None}

    def _run():
        try:
            result = fn(*args, **kwargs)
            with _export_lock:
                _export_result["done"] = True
                if result.path is not None:
                    _export_result["output_path"] = str(result.path)
                _export_result["warning"] = result.warning
        except Exception as exc:
            with _export_lock:
                _export_result["done"] = True
                _export_result["error"] = str(exc)

    _export_executor.submit(_run)


def report_export_progress(text: str) -> None:
    """Show *text* in the Export window while the export is still running."""
    with _export_lock:
        _export_result["progress"] = text


def poll_export() -> dict:
    """Non-blocking poll of export completion."""
    with _export_lock:
        return dict(_export_result)


# ── Pipeline batch submission and progress tracking ───────────────────────────
# The server-side state below is the single source of truth for batch progress.
# Poll callbacks must NOT compute progress from client-side store state: interval
# ticks can overlap in flight, so a callback may read a stale store snapshot and
# write back an undercount, silently losing completions.
_pipeline_state: dict = {
    "running": False, "scope": None, "total": 0, "done": 0,
    "errors": [], "pending_results": [],
    "phase": "pages", "verify_done": 0, "verify_total": 0,
    "blank_done": 0, "blank_total": 0,
    "margin_done": 0, "margin_total": 0,
    "text_on": False, "text_done": 0, "text_total": 0, "text_error": None,
    "pending_page_numbers": None,
    "pending_blank_pages": None,
    "pending_margin_pages": None,
    "stages": [], "stage_done": {},
}
_pipeline_state_lock = threading.Lock()


def submit_pipeline(project: dict, stage_configs: list[dict],
                    scope: str = "full_pipeline_all_pages",
                    all_pages: list[dict] | None = None) -> None:
    """Submit a pipeline batch run to a background process via thread.

    *all_pages* is the whole book in scan order for the page-number
    verification pass; defaults to the batch's own pages.
    """
    q = get_pipeline_queue()
    # Drain old messages
    while not q.empty():
        try:
            q.get_nowait()
        except Exception:
            break

    total = len([p for p in project.get("pages", []) if not p.get("is_blank", False)])
    stages = [c["stage"] for c in stage_configs
              if c.get("enabled", True) and c["stage"] != "ocr"]
    with _pipeline_state_lock:
        _pipeline_state.update(
            running=True, scope=scope, total=total, done=0,
            errors=[], pending_results=[],
            phase="pages", verify_done=0, verify_total=0,
            blank_done=0, blank_total=0,
            margin_done=0, margin_total=0,
            text_on=any(c["stage"] == "ocr" and c.get("enabled", True)
                        for c in stage_configs),
            text_done=0, text_total=0, text_error=None,
            pending_page_numbers=None,
            pending_blank_pages=None,
            pending_margin_pages=None,
            stages=stages, stage_done={},
        )

    def _run():
        try:
            from pipeline.runner import process_all
            process_all(project, stage_configs, q, scope=scope,
                        all_pages=all_pages)
        except Exception as exc:
            q.put({"type": "page_error", "page_index": -1, "error": str(exc)})
            q.put({"type": "done"})

    t = threading.Thread(target=_run, daemon=True)
    t.start()


def poll_pipeline() -> tuple[dict, list[dict], list[dict] | None,
                             list[dict] | None, dict | None]:
    """Drain the progress queue into the server-side state and return
    (progress snapshot, new page_done messages, page-number entries,
    blank-page entries, margin-normalisation payload — the last three set
    when their book pass finishes, and repeated on every later poll of
    the run: the client marks them applied in its own store).

    The snapshot carries absolute values, so applying it client-side is
    idempotent — overlapping poll requests or a lost HTTP response cannot
    corrupt the count; the next poll simply reports the same truth again.
    """
    q = get_pipeline_queue()
    with _pipeline_state_lock:
        while True:
            try:
                msg = q.get_nowait()
            except Exception:
                break
            msg_type = msg.get("type")
            if msg_type == "start":
                _pipeline_state["total"] = msg.get("total", _pipeline_state["total"])
            elif msg_type == "page_done":
                _pipeline_state["done"] += 1
                _pipeline_state["pending_results"].append(msg)
            elif msg_type == "page_error":
                _pipeline_state["done"] += 1
                _pipeline_state["errors"].append(
                    f"Page {msg.get('page_index')}: {msg.get('error', 'unknown error')}"
                )
            elif msg_type == "stage_done":
                stage = msg.get("stage")
                _pipeline_state["stage_done"][stage] = \
                    _pipeline_state["stage_done"].get(stage, 0) + 1
            elif msg_type == "margin_start":
                _pipeline_state["phase"] = "margins"
                _pipeline_state["margin_total"] = msg.get("total", 0)
                _pipeline_state["margin_done"] = 0
            elif msg_type == "margin_progress":
                _pipeline_state["margin_done"] = msg.get("done", 0)
            elif msg_type == "margin_pages":
                _pipeline_state["pending_margin_pages"] = {
                    "results": msg.get("results") or [],
                    "design": msg.get("design"),
                }
            elif msg_type == "margin_error":
                _pipeline_state["errors"].append(
                    f"Margin normalisation failed: {msg.get('error')}"
                )
            elif msg_type == "blank_start":
                _pipeline_state["phase"] = "blanks"
                _pipeline_state["blank_total"] = msg.get("total", 0)
                _pipeline_state["blank_done"] = 0
            elif msg_type == "blank_progress":
                _pipeline_state["blank_done"] = msg.get("done", 0)
            elif msg_type == "blank_pages":
                _pipeline_state["pending_blank_pages"] = msg.get("results")
            elif msg_type == "blank_error":
                _pipeline_state["errors"].append(
                    f"Blank-page detection failed: {msg.get('error')}"
                )
            elif msg_type == "verify_start":
                _pipeline_state["phase"] = "verifying"
                _pipeline_state["verify_total"] = msg.get("total", 0)
                _pipeline_state["verify_done"] = 0
            elif msg_type == "verify_progress":
                _pipeline_state["verify_done"] = msg.get("done", 0)
            elif msg_type == "page_numbers":
                _pipeline_state["pending_page_numbers"] = msg.get("results")
            elif msg_type == "verify_error":
                _pipeline_state["errors"].append(
                    f"Page-number verification failed: {msg.get('error')}"
                )
            elif msg_type == "text_progress":
                _pipeline_state["phase"] = "text"
                _pipeline_state["text_done"] = msg.get("done", 0)
                _pipeline_state["text_total"] = msg.get("total", 0)
            elif msg_type == "text_error":
                _pipeline_state["text_error"] = msg.get("error")
            elif msg_type == "done":
                _pipeline_state["running"] = False

        # The runner always sends "done" (its finally clause), after the
        # verification pass; page-count completion alone must NOT end the
        # run, or the UI would drop the verifying phase.

        results = _pipeline_state["pending_results"]
        _pipeline_state["pending_results"] = []
        # NOT popped: the page-number and blank-page payloads are re-reported
        # on every poll until a callback acknowledges applying them (their
        # carrying HTTP response can be aborted mid-flight, like any tick).
        page_numbers = _pipeline_state["pending_page_numbers"]
        blank_pages = _pipeline_state["pending_blank_pages"]
        margin_pages = _pipeline_state["pending_margin_pages"]
        snapshot = {
            "running": _pipeline_state["running"],
            "scope": _pipeline_state["scope"],
            "done": _pipeline_state["done"],
            "total": _pipeline_state["total"],
            "errors": list(_pipeline_state["errors"]),
            "phase": _pipeline_state["phase"],
            "verify_done": _pipeline_state["verify_done"],
            "verify_total": _pipeline_state["verify_total"],
            "blank_done": _pipeline_state["blank_done"],
            "blank_total": _pipeline_state["blank_total"],
            "margin_done": _pipeline_state["margin_done"],
            "margin_total": _pipeline_state["margin_total"],
            "text_on": _pipeline_state["text_on"],
            "text_done": _pipeline_state["text_done"],
            "text_total": _pipeline_state["text_total"],
            "text_error": _pipeline_state["text_error"],
            "stages": list(_pipeline_state["stages"]),
            "stage_done": dict(_pipeline_state["stage_done"]),
        }
    return snapshot, results, page_numbers, blank_pages, margin_pages
