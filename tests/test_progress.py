"""How far a run is, as runtime counts it for whoever asks."""
from __future__ import annotations

import pytest


# ── Server-side progress counting (runtime.poll_pipeline) ─────────────────────
# Regression: progress used to be computed client-side by adding each tick's
# drained count to the store's State.  Overlapping interval requests read a
# stale State and wrote back an undercount, so the bar stalled (e.g. 4/8 with
# all 8 pages done) and "running" could stay True forever.  The server-side
# state must yield absolute, idempotent snapshots instead.

@pytest.fixture
def fake_queue(monkeypatch):
    """Replace the Manager queue with a plain in-process queue and reset the
    server-side progress state as submit_pipeline would."""
    import queue as queue_mod
    import runtime
    q = queue_mod.Queue()
    monkeypatch.setattr(runtime, "_pipeline_queue", q)
    with runtime._pipeline_state_lock:
        runtime._pipeline_state.clear()
        runtime._pipeline_state.update(runtime._fresh_state(
            running=True, scope="full_pipeline_all_pages", total=8,
            positions={i: i for i in range(8)}))
    yield q
    # Later tests would wait for this run to end
    with runtime._pipeline_state_lock:
        runtime._pipeline_state.clear()
        runtime._pipeline_state.update(runtime._fresh_state())


def test_poll_pipeline_reports_absolute_progress(fake_queue):
    import runtime

    fake_queue.put({"type": "start", "total": 8, "scope": "full_pipeline_all_pages"})
    for i in range(3):
        fake_queue.put({"type": "page_done", "page_index": i, "transforms": {}})

    snapshot, results, _, _, _ = runtime.poll_pipeline()
    assert snapshot["done"] == 3 and snapshot["running"] is True
    assert [r["page_index"] for r in results] == [0, 1, 2]

    for i in range(3, 8):
        fake_queue.put({"type": "page_done", "page_index": i, "transforms": {}})
    fake_queue.put({"type": "done"})

    snapshot, results, _, _, _ = runtime.poll_pipeline(seen=3)
    assert snapshot["done"] == 8 and snapshot["running"] is False
    assert [r["page_index"] for r in results] == [3, 4, 5, 6, 7]

    # Idempotent: a poll after a lost HTTP response re-reports the same truth
    # (this is what un-sticks a client whose previous update never arrived),
    # page results included, until the client says it has applied them.
    snapshot, results, _, _, _ = runtime.poll_pipeline(seen=3)
    assert snapshot["done"] == 8 and snapshot["running"] is False
    assert len(results) == 5
    assert runtime.poll_pipeline(seen=snapshot["results_seen"])[1] == []


def test_lost_response_loses_no_page(fake_queue):
    """Who asks says how much has arrived, so the pages of a lost response
    come again."""
    import runtime
    fake_queue.put({"type": "page_done", "page_index": 0,
                    "transforms": {"crop": {"tool": "a"}}})
    runtime.poll_pipeline(seen=0)               # never arrives
    fake_queue.put({"type": "page_done", "page_index": 1, "transforms": {}})
    snapshot, results, *_ = runtime.poll_pipeline(seen=0)
    assert [result["page_index"] for result in results] == [0, 1]
    assert snapshot["results_seen"] == 2


def test_poll_pipeline_counts_errors_and_stays_running_for_verify(fake_queue):
    import runtime

    for i in range(7):
        fake_queue.put({"type": "page_done", "page_index": i, "transforms": {}})
    fake_queue.put({"type": "page_error", "page_index": 7, "error": "boom"})

    # All pages are counted, but the run only ends on "done" (which the
    # runner guarantees via try/finally) — the page-number verification
    # phase still runs after the last page.
    snapshot, _, _, _, _ = runtime.poll_pipeline()
    assert snapshot["done"] == 8
    assert snapshot["running"] is True
    assert snapshot["errors"] == ["Page 7: boom"]

    fake_queue.put({"type": "done"})
    snapshot, _, _, _, _ = runtime.poll_pipeline()
    assert snapshot["running"] is False


def test_poll_pipeline_verify_phase_and_page_numbers(fake_queue):
    import runtime

    for i in range(8):
        fake_queue.put({"type": "page_done", "page_index": i, "transforms": {}})
    fake_queue.put({"type": "verify_start", "total": 8})
    fake_queue.put({"type": "verify_progress", "done": 5})

    snapshot, _, page_numbers, _, _ = runtime.poll_pipeline()
    assert snapshot["running"] is True
    assert snapshot["phase"] == "verifying"
    assert snapshot["verify_done"] == 5 and snapshot["verify_total"] == 8
    assert page_numbers is None

    entries = [{"index": i, "number": i + 1, "kind": "arabic",
                "confidence": 0.9, "status": "verified"} for i in range(8)]
    fake_queue.put({"type": "page_numbers", "results": entries})
    fake_queue.put({"type": "done"})

    snapshot, _, page_numbers, _, _ = runtime.poll_pipeline()
    assert snapshot["running"] is False
    assert page_numbers == entries

    # Re-reported on later polls: the carrying HTTP response can be aborted,
    # so delivery is at-least-once and the client acknowledges in its store.
    _, _, page_numbers, _, _ = runtime.poll_pipeline()
    assert page_numbers == entries


def test_poll_pipeline_blank_phase_and_payload(fake_queue):
    import runtime

    fake_queue.put({"type": "blank_start", "total": 8})
    fake_queue.put({"type": "blank_progress", "done": 3})

    snapshot, _, _, blank_pages, _ = runtime.poll_pipeline()
    assert snapshot["phase"] == "blanks"
    assert snapshot["blank_done"] == 3 and snapshot["blank_total"] == 8
    assert blank_pages is None

    entries = [{"index": i, "detected_blank": i == 2, "confidence": 0.9}
               for i in range(8)]
    fake_queue.put({"type": "blank_pages", "results": entries})

    _, _, _, blank_pages, _ = runtime.poll_pipeline()
    assert blank_pages == entries
    # At-least-once delivery, like the page-number payload
    _, _, _, blank_pages, _ = runtime.poll_pipeline()
    assert blank_pages == entries


def test_poll_pipeline_margin_phase_and_payload(fake_queue):
    import runtime

    fake_queue.put({"type": "margin_start", "total": 6})
    fake_queue.put({"type": "margin_progress", "done": 2})

    snapshot, _, _, _, margin_pages = runtime.poll_pipeline()
    assert snapshot["phase"] == "margins"
    assert snapshot["margin_done"] == 2 and snapshot["margin_total"] == 6
    assert margin_pages is None

    design = {"canvas": [2000, 3000], "text_w": 1700, "text_h": 2600,
              "v_share": 0.45, "pages_used": 6}
    values = {"margin": {"params": {"pad_px": [0, 0, 0, 0]}},
              "scale": {"params": {"target_width_px": 1}}}
    for i in (0, 1):
        fake_queue.put({"type": "page_done", "page_index": i,
                        "transforms": values if i == 0 else {}})
    entries = [{"index": i, "pad_px": [100, 150, 100, 150],
                "scale_params": {"target_width_px": 2000},
                "size": [2000, 3000]} for i in (0, 1)]
    fake_queue.put({"type": "margin_pages", "results": entries,
                    "design": design})

    _, results, _, _, margin_pages = runtime.poll_pipeline()
    assert margin_pages == {"changed": 1, "pages": [0], "design": design}
    # At-least-once delivery, like the other book-pass payloads
    assert runtime.poll_pipeline()[4] == margin_pages
    # The changed page comes again as a page result, with its new values
    assert [r["page_index"] for r in results] == [0, 1, 0]
    assert results[0]["transforms"]["margin"]["params"]["pad_px"] == [0] * 4
    assert results[2]["transforms"]["margin"]["params"]["pad_px"] \
        == [100, 150, 100, 150]
    assert results[2]["transforms"]["scale"]["params"] \
        == {"target_width_px": 2000}
