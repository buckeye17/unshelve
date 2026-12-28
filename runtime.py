"""Global runtime state: background executor and inter-process queues.

Imported by callbacks that submit/poll background work.
"""
from __future__ import annotations
import copy
import multiprocessing
import os
import threading
import time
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


# ── The open book, kept for a page refresh ────────────────────────────────────
# The book itself is on disk (store.book). Which one is open, and which page is
# selected, the server remembers (this is a single-user local app).
_open_book: dict = {"input_dir": None, "ui": None}
_open_book_lock = threading.Lock()


def remember_open_book(input_dir: str | None = None, ui: dict | None = None) -> None:
    with _open_book_lock:
        if input_dir:
            _open_book["input_dir"] = str(input_dir)
        if ui:
            _open_book["ui"] = ui


def recall_open_book() -> tuple[str | None, dict | None]:
    """(book folder, ui) as last seen by the server; None before a book is
    opened."""
    with _open_book_lock:
        return _open_book["input_dir"], copy.deepcopy(_open_book["ui"])


# ── Pipeline batch submission and progress tracking ───────────────────────────
# The server-side state below is the single source of truth for batch progress.
# Poll callbacks must NOT compute progress from client-side store state: interval
# ticks can overlap in flight, so a callback may read a stale store snapshot and
# write back an undercount, silently losing completions.

def _fresh_state(**values) -> dict:
    return {
        "running": False, "scope": None, "input_dir": None,
        "total": 0, "done": 0, "errors": [],
        # Every change to a page's values since the run began, in order. A
        # client says how many it has applied and gets the rest, so a lost
        # response costs nothing.
        "results": [],
        "transforms": {},           # page index -> its latest values
        "positions": {},            # page index -> place in the page list
        "blank": set(),             # indexes of the accepted blanks
        "margin_config": None,      # place of the margin stage's settings
        "phase": "pages", "phase_started": 0.0,
        "verify_done": 0, "verify_total": 0,
        "blank_done": 0, "blank_total": 0,
        "margin_done": 0, "margin_total": 0,
        "text_on": False, "text_done": 0, "text_total": 0, "text_error": None,
        "pending_page_numbers": None,
        "pending_blank_pages": None,
        "pending_margin_pages": None,
        "stages": [], "stage_done": {},
        "cancelling": False, "cancelled": False,
        **values,
    }


_pipeline_state: dict = _fresh_state()
_pipeline_state_lock = threading.Lock()
_cancel_event = None


def _drain(q) -> None:
    """Bring the state up to date with the runner's messages (lock held)."""
    while True:
        try:
            msg = q.get_nowait()
        except Exception:
            break
        _handle_message(_pipeline_state, msg)


def running_book() -> str | None:
    """The folder of the book a batch run is working on, if any."""
    if _pipeline_thread is None:
        return None
    alive = _pipeline_thread.is_alive()     # before draining: it may end now
    with _pipeline_state_lock:
        _drain(get_pipeline_queue())
        return _pipeline_state["input_dir"] \
            if alive and _pipeline_state["running"] else None


def same_folder(a, b) -> bool:
    return bool(a) and bool(b) and \
        os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def run_status() -> dict:
    """What a client that has applied nothing yet puts in its status store to
    follow the current run."""
    with _pipeline_state_lock:
        return {
            "running": _pipeline_state["running"],
            "scope": _pipeline_state["scope"], "stage": None,
            "progress": {"done": 0, "total": _pipeline_state["total"]},
            "errors": [],
        }


def run_layout() -> dict:
    """Where the run's pages and settings sit in the project's lists, so the
    poll callback need not receive the whole project on every tick."""
    with _pipeline_state_lock:
        return {key: copy.copy(_pipeline_state[key]) for key in
                ("input_dir", "positions", "blank", "margin_config")}


def cancel_pipeline() -> None:
    """Ask the current run to stop. Pages being worked on are finished."""
    with _pipeline_state_lock:
        if not _pipeline_state["running"]:
            return
        _pipeline_state["cancelling"] = True
    if _cancel_event is not None:
        _cancel_event.set()


def submit_pipeline(input_dir, only_new: bool = False) -> dict:
    """Process the book in the background, with its settings on disk: every
    page, or with *only_new* those without a result; the passes over the
    whole book cover all pages either way. Returns the status for a client to
    follow the run with. Raises BookBusy while this or another process is at
    work on the book, or this one on any other.
    """
    from store.lock import BookBusy, acquire
    busy_with = running_book()
    if busy_with:
        raise BookBusy(f"Still processing {os.path.basename(busy_with)}. "
                       f"Wait for it to finish, or stop it first.")
    # Held until the run has ended, by the thread that runs it
    lock = acquire(input_dir, "processing the book")
    try:
        _start_run(input_dir, only_new, lock)
    except BaseException:
        lock.release()
        raise
    return run_status()


def _start_run(input_dir, only_new: bool, lock) -> None:
    global _cancel_event, _pipeline_thread
    from store.book import kept_pages, open_book, unprocessed_pages
    from store.project import store_transforms

    project = open_book(input_dir)
    stage_configs, book = project["stage_configs"], project["pages"]
    kept = kept_pages(project)
    project = {**project,
               "pages": unprocessed_pages(project) if only_new else kept}
    scope = "full_pipeline_all_pages"

    q = get_pipeline_queue()
    # Drain old messages
    while not q.empty():
        try:
            q.get_nowait()
        except Exception:
            break
    cancel = _cancel_event = _manager.Event() if _manager else threading.Event()

    with _pipeline_state_lock:
        _pipeline_state.clear()
        _pipeline_state.update(_fresh_state(
            running=True, scope=scope, input_dir=project.get("input_dir"),
            total=len([p for p in project.get("pages", [])
                       if not p.get("is_blank", False)]),
            phase_started=time.monotonic(),
            text_on=any(c["stage"] == "ocr" and c.get("enabled", True)
                        for c in stage_configs),
            stages=[c["stage"] for c in stage_configs
                    if c.get("enabled", True) and c["stage"] != "ocr"],
            transforms={p["index"]: store_transforms(p.get("transforms"))
                        for p in book},
            positions={p["index"]: i for i, p in enumerate(book)},
            blank={p["index"] for p in book if p.get("is_blank")},
            margin_config=next((i for i, c in enumerate(stage_configs)
                                if c["stage"] == "margin"), None),
        ))

    def _run():
        lock.take_over()
        try:
            from pipeline.runner import process_all
            process_all(project, stage_configs, q, scope=scope,
                        all_pages=kept, cancel=cancel)
        except Exception as exc:
            q.put({"type": "page_error", "page_index": -1, "error": str(exc)})
            q.put({"type": "done"})
        finally:
            lock.release()

    _pipeline_thread = threading.Thread(target=_run, daemon=True)
    lock.hand_over()
    _pipeline_thread.start()


# Message types that report how far one of the passes is
_PROGRESS_KEYS = {
    "margin_progress": "margin_done", "blank_progress": "blank_done",
    "verify_progress": "verify_done",
}
_ERROR_LABELS = {
    "margin_error": "Margin normalisation failed",
    "blank_error": "Blank-page detection failed",
    "verify_error": "Page-number verification failed",
    "save_error": "The results could not be saved to the project file",
}
_PHASE_COUNTS = {
    "pages": ("done", "total"), "margins": ("margin_done", "margin_total"),
    "blanks": ("blank_done", "blank_total"),
    "verifying": ("verify_done", "verify_total"),
    "text": ("text_done", "text_total"),
}


def _enter_phase(state: dict, phase: str) -> None:
    if state["phase"] != phase:
        state["phase"] = phase
        state["phase_started"] = time.monotonic()


def _set_page_result(state: dict, index: int, transforms: dict) -> None:
    state["transforms"][index] = transforms
    state["results"].append({"page_index": index, "transforms": transforms})


def _apply_margins(state: dict, entries: list[dict]) -> list[int]:
    """Bring the pages' values in line with what the margin pass rendered.
    Returns the places in the book of the pages it changed."""
    changed = []
    for entry in entries:
        transforms = copy.deepcopy(state["transforms"].get(entry["index"]) or {})
        if not transforms.get("margin"):
            continue
        transforms["margin"]["params"]["pad_px"] = entry["pad_px"]
        if entry.get("scale_params") and transforms.get("scale"):
            transforms["scale"]["params"] = entry["scale_params"]
        _set_page_result(state, entry["index"], transforms)
        changed.append(state["positions"].get(entry["index"], entry["index"]))
    return sorted(changed)


def _handle_message(state: dict, msg: dict) -> None:
    from store.project import store_transforms
    msg_type = msg.get("type")
    if msg_type == "start":
        state["total"] = msg.get("total", state["total"])
    elif msg_type == "page_done":
        state["done"] += 1
        _set_page_result(state, msg["page_index"],
                         store_transforms(msg.get("transforms")))
    elif msg_type == "page_error":
        state["done"] += 1
        state["errors"].append(
            f"Page {msg.get('page_index')}: {msg.get('error', 'unknown error')}")
    elif msg_type == "stage_done":
        stage = msg.get("stage")
        state["stage_done"][stage] = state["stage_done"].get(stage, 0) + 1
    elif msg_type == "margin_start":
        _enter_phase(state, "margins")
        state.update(margin_total=msg.get("total", 0), margin_done=0)
    elif msg_type == "blank_start":
        _enter_phase(state, "blanks")
        state.update(blank_total=msg.get("total", 0), blank_done=0)
    elif msg_type == "verify_start":
        _enter_phase(state, "verifying")
        state.update(verify_total=msg.get("total", 0), verify_done=0)
    elif msg_type in _PROGRESS_KEYS:
        state[_PROGRESS_KEYS[msg_type]] = msg.get("done", 0)
    elif msg_type == "text_progress":
        _enter_phase(state, "text")
        state.update(text_done=msg.get("done", 0), text_total=msg.get("total", 0))
    elif msg_type == "margin_pages":
        pages = _apply_margins(state, msg.get("results") or [])
        state["pending_margin_pages"] = {
            "changed": len(pages), "pages": pages,
            "design": msg.get("design"),
        }
    elif msg_type == "blank_pages":
        state["pending_blank_pages"] = msg.get("results")
    elif msg_type == "page_numbers":
        state["pending_page_numbers"] = msg.get("results")
    elif msg_type in _ERROR_LABELS:
        state["errors"].append(f"{_ERROR_LABELS[msg_type]}: {msg.get('error')}")
    elif msg_type == "text_error":
        state["text_error"] = msg.get("error")
    elif msg_type == "done":
        # Always sent (the runner's finally clause), after the last pass.
        # Page-count completion alone must NOT end the run, or the UI would
        # drop the passes over the whole book.
        state["running"] = False
        state["cancelled"] = bool(msg.get("cancelled"))


def _seconds_left(state: dict) -> int | None:
    """Rough time the current step still needs; None while it is too early
    to tell."""
    done, total = (state[key] for key in _PHASE_COUNTS[state["phase"]])
    elapsed = time.monotonic() - state["phase_started"]
    if not total or done < 3 or elapsed < 5 or done >= total:
        return None
    return round(elapsed * (total - done) / done)


def poll_pipeline(seen: int = 0) -> tuple[dict, list[dict], list[dict] | None,
                                          list[dict] | None, dict | None]:
    """Drain the progress queue into the server-side state and return
    (progress snapshot, page results after the first *seen*, page-number
    entries, blank-page entries, margin-normalisation payload — the last
    three set when their book pass finishes, and repeated on every later
    poll of the run: the client marks them applied in its own store).

    The snapshot carries absolute values, so applying it client-side is
    idempotent — overlapping poll requests or a lost HTTP response cannot
    corrupt the count; the next poll simply reports the same truth again.
    Page results work the same way: the client stores the snapshot's
    ``results_seen`` once it has applied them and passes it back as *seen*.
    """
    q = get_pipeline_queue()
    with _pipeline_state_lock:
        state = _pipeline_state
        _drain(q)
        snapshot = {key: copy.copy(state[key]) for key in (
            "running", "scope", "done", "total", "errors", "phase",
            "verify_done", "verify_total", "blank_done", "blank_total",
            "margin_done", "margin_total",
            "text_on", "text_done", "text_total", "text_error",
            "stages", "stage_done", "cancelling", "cancelled")}
        snapshot["results_seen"] = len(state["results"])
        snapshot["seconds_left"] = _seconds_left(state)
        return (snapshot, state["results"][seen:], state["pending_page_numbers"],
                state["pending_blank_pages"], state["pending_margin_pages"])
