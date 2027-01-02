"""Processing a new folder with the default settings, thumbnails included."""
from __future__ import annotations
import os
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


def test_a_new_folder_is_processed_with_its_thumbnails(
        scan_dir, no_run_left):
    import runtime
    from runtime import get_pipeline_queue
    from store.book import open_book, unprocessed_pages

    open_book(scan_dir)
    runtime.submit_pipeline(scan_dir, only_new=True)
    assert runtime.same_folder(runtime.running_book(), scan_dir)
    cache_dir = scan_dir / ".unshelve"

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

    # Processed outputs exist, with thumbnails
    for i in range(2):
        assert (cache_dir / f"scan_{i:03d}_processed.png").exists()
        assert (cache_dir / f"scan_{i:03d}_thumb.jpg").exists()

    # Nothing is left to process when it is opened again
    runtime._pipeline_thread.join(20)
    assert not unprocessed_pages(open_book(scan_dir))


def test_a_page_scanned_again_is_processed_without_its_old_choices(
        scan_dir, no_run_left):
    import runtime
    from pipeline import edits
    from runtime import get_pipeline_queue
    from store.book import open_book, scanned_again, unprocessed_pages
    from store.project import page_overrides

    def run() -> list[str]:
        runtime.submit_pipeline(scan_dir, only_new=True)
        msgs = _drain_queue_until_done(get_pipeline_queue())
        runtime._pipeline_thread.join(20)
        return [m["filename"] for m in msgs if m["type"] == "page_done"]

    open_book(scan_dir)
    assert len(run()) == 2
    name = "scan_001.png"
    edits.change_tool(scan_dir, name, "crop", "manual_crop",
                      {"crop_box": [60, 60, 200, 200]})
    page = open_book(scan_dir)["pages"][1]
    assert page_overrides(page["transforms"]) and page["cropped_as"]
    assert not run()
    # The new scan is another size, where the old crop would be wrong
    (scan_dir / "rescans").mkdir()
    new = scan_dir / "rescans" / name
    with Image.open(scan_dir / name) as image:
        image.resize((image.width * 2, image.height * 2)).save(new)
    later = time.time() + 60
    os.utime(new, (later, later))
    assert [p["filename"] for p in unprocessed_pages(open_book(scan_dir))] \
        == [name]
    assert run() == [name]
    project = open_book(scan_dir)
    page = project["pages"][1]
    assert not page_overrides(page["transforms"]) and not page["cropped_as"]
    left, top, right, bottom = page["transforms"]["crop"]["params"]["crop_box"]
    assert right > 400 and bottom > 400
    assert not unprocessed_pages(project) and not scanned_again(project)
