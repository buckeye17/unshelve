"""The pipeline progress modal opens with a progress bar while a batch run is
active and closes itself when the run finishes."""
from __future__ import annotations

import pytest


def _ids(component) -> set[str]:
    """Collect all component ids in a Dash component tree."""
    found = set()
    stack = [component]
    while stack:
        node = stack.pop()
        comp_id = getattr(node, "id", None)
        if isinstance(comp_id, str):
            found.add(comp_id)
        children = getattr(node, "children", None)
        if children is None:
            continue
        if isinstance(children, (list, tuple)):
            stack.extend(children)
        else:
            stack.append(children)
    return found


def test_modal_contains_expected_ids():
    from components.progress_modal import build_progress_modal
    modal = build_progress_modal()
    assert modal.id == "pipeline-progress-modal"
    assert not modal.opened
    ids = _ids(modal)
    assert {"pipeline-progress-bars", "pipeline-progress-label",
            "pipeline-progress-errors"} <= ids


def test_modal_closed_when_idle():
    from callbacks.poll_callbacks import cb_render_progress_modal
    opened, bars, label, errors, *_ = cb_render_progress_modal(
        {"running": False, "progress": {"done": 0, "total": 0}, "errors": []})
    assert opened is False
    assert bars == []

    # None status (initial render) must not open the modal either
    opened, *_ = cb_render_progress_modal(None)
    assert opened is False


def _bar_values(bars) -> list[float]:
    """Progress value of each row (label div, progress div)."""
    return [row.children[1].children.value for row in bars]


def test_modal_shows_one_bar_per_stage_plus_verify():
    from callbacks.poll_callbacks import cb_render_progress_modal
    status = {
        "running": True,
        "scope": "full_pipeline_all_pages",
        "stage": None,
        "progress": {"done": 3, "total": 12},
        "errors": [],
        "stages": ["deskew", "crop", "margin"],
        "stage_done": {"deskew": 6, "crop": 3},
        "phase": "pages",
    }
    opened, bars, label, errors, *_ = cb_render_progress_modal(status)
    assert opened is True
    assert len(bars) == 6   # three stages + margins + blank pass + page numbers
    assert _bar_values(bars) == [pytest.approx(50.0), pytest.approx(25.0),
                                 0, 0, 0, 0]
    assert "3 / 12" in label
    assert errors == ""


def test_modal_verifying_phase_fills_verify_bar():
    from callbacks.poll_callbacks import cb_render_progress_modal
    status = {
        "running": True,
        "scope": "full_pipeline_all_pages",
        "progress": {"done": 12, "total": 12},
        "errors": [],
        "stages": ["crop"],
        "stage_done": {"crop": 12},
        "phase": "verifying",
        "verify_done": 5,
        "verify_total": 20,
    }
    opened, bars, label, errors, *_ = cb_render_progress_modal(status)
    assert opened is True
    assert _bar_values(bars)[-1] == pytest.approx(25.0)
    assert "Verifying page numbers: 5 / 20" in label


def test_modal_handles_zero_total_and_errors():
    from callbacks.poll_callbacks import cb_render_progress_modal
    status = {
        "running": True,
        "scope": "full_pipeline_all_pages",
        "stage": None,
        "progress": {"done": 0, "total": 0},
        "errors": ["Page 2: boom"],
        "stages": ["crop"],
        "stage_done": {},
    }
    opened, bars, label, errors, *_ = cb_render_progress_modal(status)
    assert opened is True
    assert _bar_values(bars) == [0, 0, 0, 0]   # no division by zero
    assert "1 page(s) failed" in errors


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
    """The client only ever says it applied what a response that arrived told
    it, so the pages of a lost one come again."""
    from callbacks.poll_callbacks import cb_poll_pipeline

    status = {"running": True}
    fake_queue.put({"type": "page_done", "page_index": 0,
                    "transforms": {"crop": {"tool": "a"}}})
    cb_poll_pipeline(1, status)                 # never reaches the browser
    fake_queue.put({"type": "page_done", "page_index": 1, "transforms": {}})
    project, new_status, _ = cb_poll_pipeline(2, status)
    patched = [op["location"][1] for op in project.to_plotly_json()["operations"]]
    assert patched == [0, 1]
    seen = [op["params"]["value"]
            for op in new_status.to_plotly_json()["operations"]
            if op["location"] == ["results_seen"]]
    assert seen == [2]


def test_time_left_and_stop_button():
    from callbacks.poll_callbacks import cb_render_progress_modal
    status = {"running": True, "progress": {"done": 3, "total": 12},
              "seconds_left": 200}
    _, _, label, _, button, disabled = cb_render_progress_modal(status)
    assert "about 3 minutes left" in label and (button, disabled) == ("Stop", False)
    *_, button, disabled = cb_render_progress_modal({**status, "cancelling": True})
    assert (button, disabled) == ("Stopping…", True)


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
