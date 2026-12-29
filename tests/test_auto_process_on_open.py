"""Opening a directory auto-processes all images with default settings and
regenerates thumbnails from the processed result."""
from __future__ import annotations
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def scan_dir(tmp_path: Path) -> Path:
    """Two synthetic 'scanned pages': light page on dark background."""
    rng = np.random.default_rng(0)
    for i in range(2):
        canvas = np.full((400, 300, 3), 40, dtype=np.uint8)          # dark desk
        page = rng.normal(225, 8, (300, 200, 3)).clip(0, 255).astype(np.uint8)
        page[60:65, 30:170] = 30                                      # fake text lines
        page[100:105, 30:170] = 30
        canvas[50:350, 50:250] = page
        Image.fromarray(canvas).save(tmp_path / f"scan_{i:03d}.png")
    return tmp_path


def _drain_queue_until_done(q, timeout: float = 180.0) -> list[dict]:
    msgs = []
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            msg = q.get(timeout=5)
        except Exception:
            continue
        msgs.append(msg)
        if msg.get("type") == "done":
            return msgs
    pytest.fail("timed out waiting for pipeline 'done' message")


@pytest.fixture
def no_run_left():
    """The test takes the messages of the run off the queue itself, so the
    server never hears of its end, and later tests would wait for it."""
    yield
    import runtime
    with runtime._pipeline_state_lock:
        runtime._pipeline_state.clear()
        runtime._pipeline_state.update(runtime._fresh_state())


def test_open_directory_auto_processes_and_updates_thumbnails(
        scan_dir, no_run_left):
    from callbacks.project_callbacks import cb_load_project, _thumb_done
    from runtime import get_pipeline_queue

    out = cb_load_project(1, None, str(scan_dir))
    (project_dict, ui, dlg_style, notify,
     loading, poll_disabled, pipe_status, accordion_state, error) = out

    # Pipeline was auto-submitted for both pages
    assert isinstance(pipe_status, dict), "pipeline was not auto-submitted on open"
    assert pipe_status["running"] is True
    assert pipe_status["progress"]["total"] == 2

    # Raw thumbnails are generated first by the background thumb worker
    assert _thumb_done.wait(timeout=30)
    cache_dir = scan_dir / ".unshelve"
    raw_thumb_mtimes = {p.name: p.stat().st_mtime_ns
                        for p in cache_dir.glob("*_thumb.jpg")}
    assert len(raw_thumb_mtimes) == 2

    # Pipeline completes all pages without stage errors
    msgs = _drain_queue_until_done(get_pipeline_queue())
    page_done = [m for m in msgs if m.get("type") == "page_done"]
    page_err = [m for m in msgs if m.get("type") == "page_error"]
    assert not page_err
    assert len(page_done) == 2
    for m in page_done:
        # Failed stages report warnings prefixed "ERROR:" (see pipeline.runner);
        # other warnings (e.g. missing EXIF tag) are informational.
        errors = [w for r in m["transforms"].values()
                  for w in r.get("warnings", []) if w.startswith("ERROR:")]
        assert not errors, f"stage errors on page {m['page_index']}: {errors}"
        assert m["transforms"], "no stages were applied"

    # Processed outputs exist and thumbnails were regenerated from them
    for i in range(2):
        proc = cache_dir / f"scan_{i:03d}_processed.png"
        thumb = cache_dir / f"scan_{i:03d}_thumb.jpg"
        assert proc.exists()
        assert thumb.stat().st_mtime_ns > raw_thumb_mtimes[thumb.name], \
            f"{thumb.name} still shows the raw image"

    # Re-opening the same directory must not resubmit the pipeline
    from dash import no_update
    import runtime
    runtime._pipeline_thread.join(20)
    out2 = cb_load_project(1, None, str(scan_dir))
    assert out2[6] is no_update
