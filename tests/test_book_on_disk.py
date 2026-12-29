"""The book's state on disk: decisions are kept at once, by one writer at a
time, and every result says which code made it."""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from dash import no_update
from PIL import Image

from store import book as books
from store import lock
from store.cache import ImageCache
from store.project import Project

ROOT = Path(__file__).parent.parent


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "My Book"
    d.mkdir()
    for i in range(3):
        Image.fromarray(np.full((40, 30, 3), 230, np.uint8)).save(d / f"s{i}.png")
    return d


def _file(folder) -> dict:
    return json.loads((folder / "project.unshelve.json").read_text("utf-8"))


# ── Decisions ─────────────────────────────────────────────────────────────────

def test_every_decision_in_the_app_is_on_disk_at_once(folder, monkeypatch):
    """What used to wait for Save: blanks, reviewed pages, stage switches."""
    from callbacks import pipeline_callbacks
    from callbacks.blank_callbacks import cb_accept_blanks, cb_toggle_blank
    from callbacks.page_callbacks import cb_mark_reviewed
    ImageCache(folder / ".unshelve").save_blank(
        "s2.png", {"detected_blank": True, "confidence": 0.95})
    project = books.open_book(folder)

    cb_toggle_blank(1, {"selected_page_index": 0}, project)
    assert [p["is_blank"] for p in _file(folder)["pages"]] == [True, False, False]
    cb_accept_blanks(1, project)
    assert [p["is_blank"] for p in _file(folder)["pages"]] == [True, False, True]

    project["pages"][1]["page_number"] = {"status": "suspect"}
    cb_mark_reviewed(1, {"selected_page_index": 1}, project)
    assert _file(folder)["pages"][1]["reviewed"] == ["breaks page order"]

    class Click:
        triggered_id = {"index": 1}
    monkeypatch.setattr(pipeline_callbacks, "ctx", Click)
    pipeline_callbacks.cb_toggle_stage_enabled([1], project)
    assert _file(folder)["stage_configs"][1]["stage"] == "deskew"
    assert _file(folder)["stage_configs"][1]["enabled"] is False


def test_a_decision_leaves_everyone_elses_alone(folder):
    """The browser's copy is older than what an agent did since."""
    from callbacks.blank_callbacks import cb_toggle_blank
    in_browser = books.open_book(folder)
    books.set_reviewed(folder, "s2.png", ["check crop"])
    books.set_stage_enabled(folder, "deskew", False)
    cb_toggle_blank(1, {"selected_page_index": 0}, in_browser)
    now = books.open_book(folder)
    assert now["pages"][0]["is_blank"] is True
    assert now["pages"][2]["reviewed"] == ["check crop"]
    assert books.find_stage(now, "deskew")["enabled"] is False


def test_settings_replace_tools_and_values(folder):
    books.set_stages(folder, {"deskew": "projection_profile_deskew"},
                     {"deskew": {"skew_angle_degrees": 1.0}})
    books.set_margin_design(folder, {"canvas": [10, 20]})
    configs = books.set_stages(folder, {}, {})
    deskew = next(c for c in configs if c["stage"] == "deskew")
    assert deskew["tool_name"] == "projection_profile_deskew"
    assert deskew["manual_params"] == {}
    margin = books.find_stage(_file(folder), "margin")
    assert margin["params"]["book_design"] == {"canvas": [10, 20]}


def test_nothing_is_saved_when_a_change_fails(folder):
    books.open_book(folder)
    before = _file(folder)
    with pytest.raises(books.BookError):
        books.set_blank(folder, ["s0.png", "nope.png"], True)
    assert _file(folder) == before


# ── Opening ───────────────────────────────────────────────────────────────────

def test_a_copied_book_works_on_the_copy(folder, tmp_path):
    import shutil
    books.set_blank(folder, ["s0.png"], True)
    copy = tmp_path / "copy"
    shutil.copytree(folder, copy)
    project = books.open_book(copy)
    assert project["input_dir"] == str(copy)
    assert project["pages"][0]["is_blank"] is True
    books.set_blank(copy, ["s1.png"], True)
    assert _file(folder)["pages"][1]["is_blank"] is False


def test_a_damaged_project_file_is_kept(folder):
    (folder / "project.unshelve.json").write_text('{"pages": [', "utf-8")
    notices = []
    assert len(books.open_book(folder, notices)["pages"]) == 3
    kept = folder / "project.unshelve.damaged.json"
    assert kept.read_text("utf-8") == '{"pages": [' and kept.name in notices[0]
    assert len(_file(folder)["pages"]) == 3


def test_new_scans_are_added_and_reopening_changes_nothing(folder):
    books.open_book(folder)
    Image.new("RGB", (30, 40)).save(folder / "s3.png")
    assert [p["index"] for p in books.open_book(folder)["pages"]] == [0, 1, 2, 3]
    file = folder / "project.unshelve.json"
    before = file.stat().st_mtime_ns
    books.open_book(folder)
    assert file.stat().st_mtime_ns == before


@pytest.mark.parametrize("make", [lambda d: d / "nope", lambda d: d])
def test_what_is_no_book_is_refused(tmp_path, make):
    with pytest.raises(books.BookError):
        books.open_book(make(tmp_path))
    assert not (tmp_path / "project.unshelve.json").exists()


# ── One writer at a time ──────────────────────────────────────────────────────

_HOLDER = """
import sys, time
from store import lock
lock.holder_name = "the command line"
with lock.book_lock(sys.argv[1], "processing the book"):
    print("held", flush=True)
    time.sleep(60)
"""


@pytest.fixture
def other_process(folder):
    """Another process that is processing the book."""
    process = subprocess.Popen([sys.executable, "-c", _HOLDER, str(folder)],
                               cwd=ROOT, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == "held"
    yield process
    process.kill()
    process.wait()


def test_another_process_keeps_the_book_to_itself(folder, other_process,
                                                  monkeypatch):
    import runtime
    monkeypatch.setattr(lock, "DEFAULT_WAIT", 0.2)
    from callbacks.blank_callbacks import cb_toggle_blank
    with pytest.raises(lock.BookBusy, match="in use by the command line "
                                            r"\(processing the book, since "):
        lock.acquire(folder, "trying", wait=0)

    project = books.open_book(folder)           # looking is fine
    assert len(project["pages"]) == 3
    assert not (folder / "project.unshelve.json").exists()
    patch, notice = cb_toggle_blank(1, {"selected_page_index": 0}, project)
    assert patch is no_update and "the command line" in notice[0].children
    with pytest.raises(lock.BookBusy):
        runtime.submit_pipeline(folder)

    # The lock goes with the process, even one that is killed
    other_process.kill()
    other_process.wait()
    books.set_blank(folder, ["s0.png"], True)
    assert _file(folder)["pages"][0]["is_blank"] is True


def test_threads_take_turns(folder):
    """20 changes at the same time: none is lost."""
    books.open_book(folder)

    def add(i):
        with books.change(folder) as project:
            project["pages"][0]["reviewed"].append(str(i))
    threads = [threading.Thread(target=add, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(_file(folder)["pages"][0]["reviewed"], key=int) \
        == [str(i) for i in range(20)]


def test_a_lock_can_be_taken_twice_and_handed_over(folder):
    held = lock.acquire(folder, "a")
    with lock.book_lock(folder, "b"):
        pass
    seen = []

    def other():
        try:
            lock.acquire(folder, "c", wait=0)
        except lock.BookBusy as exc:
            seen.append(str(exc))
        held.take_over()
        with lock.book_lock(folder, "d", wait=0):
            seen.append("in")
        held.release()
    held.hand_over()
    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert "(a, since" in seen[0] and seen[1] == "in"
    lock.acquire(folder, "e", wait=0).release()


# ── Runs ──────────────────────────────────────────────────────────────────────

def _fake_worker(args):
    return {"page_index": args[0], "filename": args[2], "transforms": {}}


def _run(folder, monkeypatch, cancel=None) -> list[dict]:
    from pipeline import runner
    from version import loaded_commit
    cache = ImageCache(folder / ".unshelve")

    def in_pool(worker, args_list, cancel, on_done):
        for args in args_list:
            cache.save_transforms(args[2], {"crop": {
                "tool_name": "t", "params": {"a": 1}}}, commit=loaded_commit())
        runner._check_cancel(cancel)
    monkeypatch.setattr(runner, "_run_in_pool", in_pool)
    for name in ("_detect_blank_pages", "_verify_page_numbers"):
        monkeypatch.setattr(runner, name, lambda *a, **k: None)
    project, q = books.open_book(folder), queue.Queue()
    runner.process_all(project, project["stage_configs"], q, cancel=cancel)
    return list(q.queue)


def test_which_code_may_make_a_page_differently(tmp_path, monkeypatch):
    import version

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], cwd=tmp_path, check=True, capture_output=True)

    def commit(name) -> str:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"# {name}")
        git("add", ".")
        git("commit", "-m", name)
        return version.current_commit()
    monkeypatch.setattr(version, "BASE_DIR", tmp_path)
    assert not version.makes_pages_anew(None)       # no git: nobody can tell
    git("init")
    first = commit("config.py")
    crop = commit("pipeline/stages/crop.py")
    commit("pipeline/book/layout.py")               # worked out at each export
    last = commit("agent/jobs.py")
    assert version.makes_pages_anew(first)
    assert not version.makes_pages_anew(crop)
    assert not version.makes_pages_anew(last)
    assert version.makes_pages_anew(None)           # before it was recorded
    assert version.makes_pages_anew(f"{last}-dirty")
    assert version.makes_pages_anew("0123456789ab")
    (tmp_path / "pipeline/stages/crop.py").write_text("# not committed")
    assert version.makes_pages_anew(last)


def test_a_run_records_the_code_that_did_it(folder, monkeypatch):
    import version
    assert version.current_commit() and version.app_version()
    monkeypatch.setattr(version, "loaded_commit", lambda: "aaa")
    monkeypatch.setattr(version, "current_commit", lambda: "bbb-dirty")
    messages = _run(folder, monkeypatch)
    assert [m["type"] for m in messages][-1] == "done"
    assert not [m for m in messages if "error" in m["type"]]
    data = _file(folder)
    assert data["processed"]["commit"] == "bbb-dirty"
    assert data["processed"]["version"] == version.app_version()
    assert data["processed"]["at"][:2] == "20"
    assert [p["commit"] for p in data["pages"]] == ["aaa"] * 3
    assert all(p["transforms"]["crop"]["params"] == {"a": 1}
               for p in data["pages"])


def test_a_stopped_run_keeps_its_pages_but_is_not_recorded(folder, monkeypatch):
    cancel = threading.Event()
    cancel.set()
    assert _run(folder, monkeypatch, cancel)[-1]["cancelled"] is True
    data = _file(folder)
    assert data["processed"] is None
    assert all(p["transforms"]["crop"] for p in data["pages"])


def test_editing_a_page_keeps_the_commit_that_processed_it(folder):
    cache = ImageCache(folder / ".unshelve")
    cache.save_transforms("s0.png", {"crop": {}}, commit="aaa")
    cache.save_transforms("s0.png", {"crop": {"params": {"x": 1}}})
    assert cache.load_page_result("s0.png") == ({"crop": {"params": {"x": 1}}},
                                                "aaa")
    assert "_commit" not in cache.load_transforms("s0.png")


def test_a_run_in_the_app_holds_the_book_until_it_ends(folder, monkeypatch):
    import runtime
    from pipeline import runner
    go_on, seen = threading.Event(), {}

    def process_all(project, configs, q, all_pages=None, **kwargs):
        seen.update(new=[p["filename"] for p in project["pages"]],
                    all=len(all_pages))
        go_on.wait(20)
        books.set_blank(folder, ["s2.png"], True)     # the run itself may
        q.put({"type": "done"})
    monkeypatch.setattr(runner, "process_all", process_all)
    monkeypatch.setattr(runtime, "_pipeline_queue", queue.Queue())
    ImageCache(folder / ".unshelve").save_processed(
        "s0.png", np.zeros((40, 30, 3), np.uint8))

    status = runtime.submit_pipeline(folder, only_new=True)
    assert status["running"] and status["progress"]["total"] == 2
    with pytest.raises(lock.BookBusy, match="Still processing My Book"):
        runtime.submit_pipeline(folder)
    with pytest.raises(lock.BookBusy):
        lock.acquire(folder, "changing a page", wait=0)
    go_on.set()
    runtime._pipeline_thread.join(20)
    assert seen == {"new": ["s1.png", "s2.png"], "all": 3}
    assert runtime.running_book() is None
    lock.acquire(folder, "afterwards", wait=0).release()
    assert _file(folder)["pages"][2]["is_blank"] is True


# ── Editing a page ────────────────────────────────────────────────────────────

@pytest.fixture
def printed(tmp_path, monkeypatch):
    """A one-page book with some print on it; page numbers aren't read."""
    from pipeline import runner
    monkeypatch.setattr(
        runner, "compute_page_numbers", lambda d, pages: [
            {"index": p["index"], "number": 7, "status": "verified"}
            for p in pages])
    page = np.full((600, 420, 3), 235, np.uint8)
    for y in range(80, 520, 30):
        page[y:y + 10, 60:360] = 30
    Image.fromarray(page).save(tmp_path / "p.png")
    books.open_book(tmp_path)
    runner.reset_page(tmp_path, "p.png",
                      books.open_book(tmp_path)["stage_configs"])
    books.open_book(tmp_path)
    return tmp_path


def test_page_edits_are_kept_without_a_browser(printed):
    from pipeline import edits
    from version import loaded_commit
    edited = edits.set_values(printed, "p.png", "deskew",
                              {"skew_angle_degrees": 1.5})
    assert edited["pages"][0]["page_number"]["number"] == 7
    page = _file(printed)["pages"][0]
    on_disk = {s: e for s, e in page["transforms"].items() if e}
    assert on_disk == edited["pages"][0]["transforms"]
    assert page["transforms"]["deskew"]["params"]["skew_angle_degrees"] == 1.5
    assert page["transforms"]["deskew"]["manual_override"] is True
    assert page["commit"] == loaded_commit()

    box = page["transforms"]["crop"]["params"]["crop_box"]
    edits.change_tool(printed, "p.png", "crop", "manual_crop")
    crop = _file(printed)["pages"][0]["transforms"]["crop"]
    assert crop["tool"] == "manual_crop" and crop["params"]["crop_box"] == box

    edits.reset_stage(printed, "p.png", "deskew")
    page = _file(printed)["pages"][0]
    assert page["transforms"]["deskew"]["manual_override"] is False
    edits.reset_page(printed, "p.png")
    page = _file(printed)["pages"][0]
    assert not any(e and (e["tool_override"] or e["manual_override"])
                   for e in page["transforms"].values())


def test_edits_that_make_no_sense_are_refused(printed):
    from pipeline import edits
    books.set_stage_enabled(printed, "deskew", False)
    with pytest.raises(edits.EditRefused):
        edits.reset_stage(printed, "p.png", "deskew")
    with pytest.raises(books.BookError):
        edits.reset_page(printed, "q.png")
    books.set_blank(printed, ["p.png"], True)
    with pytest.raises(edits.EditRefused):
        edits.set_values(printed, "p.png", "crop", {"crop_box": [0, 0, 9, 9]})


def test_export_without_the_app(printed):
    from exporters.run import export_book
    lines = []
    result = export_book(printed, "pdf", {"page_size": "", "jpeg_quality": None},
                         lines.append)
    assert result.path == printed / f"{printed.name}.pdf" and result.path.exists()
    assert lines[-1].startswith("Writing")
    with pytest.raises(ValueError, match="Unknown format"):
        export_book(printed, "doc")
