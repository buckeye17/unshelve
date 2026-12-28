"""What agents and the command line can do: agent.commands, cli.py and
mcp_server.py, and what the web app shows of it."""
from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from dash import no_update
from dash.exceptions import PreventUpdate
from PIL import Image

import cli
from agent import commands
from store import book as books
from store import journal, lock
from store.cache import ImageCache

ROOT = Path(__file__).parent.parent
BOX = [60, 80, 360, 520]


def _printed_page() -> np.ndarray:
    page = np.full((600, 420, 3), 235, np.uint8)
    for y in range(80, 520, 30):
        page[y:y + 10, 60:360] = 30
    return page


@pytest.fixture
def raw(tmp_path):
    """A book of three scans that was never processed."""
    folder = tmp_path / "My Book"
    (folder / "jpgs").mkdir(parents=True)
    for i in range(3):
        Image.fromarray(_printed_page()).save(folder / "jpgs" / f"s{i}.png")
    return folder


@pytest.fixture
def book(raw, monkeypatch):
    """The same, processed; the page numbers aren't read."""
    from pipeline import runner
    monkeypatch.setattr(
        runner, "compute_page_numbers", lambda d, pages: [
            {"index": p["index"], "number": p["index"] + 7,
             "kind": "arabic", "status": "verified"} for p in pages])
    cache = ImageCache(raw / ".unshelve")
    crop = {"tool_name": "tight_text_crop", "confidence": 0.9, "warnings": [],
            "params": {"crop_box": BOX, "page_box": [0, 0, 420, 600]}}
    for i in range(3):
        cache.save_processed(f"s{i}.png", _printed_page())
        cache.save_transforms(f"s{i}.png", {"crop": crop}, commit="abc")
    with books.change(raw) as project:
        for i, page in enumerate(project["pages"]):
            page["page_number"] = {"number": i + 7, "status": "verified"}
    return raw


def _put_in_review(folder, filename="s1.png", **number):
    with books.change(folder) as project:
        books.find_page(project, filename)["page_number"] = {
            "status": "unknown", **number}


# ── Looking ───────────────────────────────────────────────────────────────────

def test_status_says_what_is_left(raw, book):
    _put_in_review(book)
    text = commands.status(str(book / "jpgs"))      # the scans' folder will do
    assert "3 scans, 3 processed" in text
    assert "p.2  s1.png  order unconfirmed" in text
    assert "Export: 1 page(s) are waiting in Review: p.2" in text
    commands.accept(str(book), "2", why="chapter opening")
    text = commands.status(f'"{book}"')
    assert "In Review: nothing" in text and "Export: ready" in text


def test_an_unprocessed_book_is_not_ready(raw):
    text = commands.status(str(raw))
    assert "3 still to process" in text and "Export: 3 page(s)" in text


def test_page_info_names_what_can_be_changed(book):
    text = commands.page_info(str(book), "s1.png")
    assert "p.2 of 3, s1.png" in text
    assert "p.1 #7 verified, >p.2 #8 verified, p.3 #9 verified" in text
    assert "crop: tight_text_crop, crop_box=[60, 80, 360, 520]" in text
    assert "manual_crop" in text and "dewarp: off" in text


@pytest.mark.parametrize("page", ["0", "4", "nope.png"])
def test_a_page_that_is_not_there(book, page):
    with pytest.raises(commands.EXPECTED):
        commands.page_info(str(book), page)


def test_rulers_count_pixels_of_the_full_image(book):
    """The crop frame is drawn where the rulers say it is, at any size."""
    from agent.pictures import _RULER
    for size in (300, 634):
        shot = commands.look(str(book), "1", "before_crop", size=size)
        assert "420 x 600" in shot.text and "[60, 80, 360, 520]" in shot.text
        image = np.asarray(Image.open(io.BytesIO(shot.jpeg))).astype(int)
        assert max(image.shape) == size
        scale = (size - _RULER) / 600
        red = (image[..., 0] - image[..., 1] > 90)[_RULER:, _RULER:]
        rows, columns = np.nonzero(red.sum(1) > 50)[0], np.nonzero(red.sum(0) > 50)[0]
        found = np.array([columns[0], rows[0], columns[-1], rows[-1]])
        # Around the box, so that it covers no letter at its edge
        assert np.allclose(found, np.array(BOX) * scale + [-3, -3, 2, 2],
                           atol=1.5)


def test_look_at_a_region_and_refuse_nonsense(book):
    shot = commands.look(str(book), "1", "scan", region=[50, 70, 150, 120])
    assert "region [50, 70, 150, 120]" in shot.text
    assert Image.open(io.BytesIO(shot.jpeg)).size == (134, 84)  # not enlarged
    for bad in ({"region": [900, 900, 950, 950]}, {"region": [1, 2]},
                {"view": "nothing"}, {"size": 9}):
        with pytest.raises(commands.EXPECTED):
            commands.look(str(book), "1", **bad)


def test_sheet_of_pages(book):
    commands.mark_blank(str(book), "3", why="empty")
    shot = commands.sheet(str(book), "1-12")
    assert shot.text == "finished: p.1, p.2, p.3"
    image = Image.open(io.BytesIO(shot.jpeg))
    assert min(image.getpixel((2 * 380 + 100, 300))) > 250  # blank: white
    assert commands.sheet(str(book), "1-3", "before_crop").jpeg != shot.jpeg
    with pytest.raises(commands.Refused, match="at most 12"):
        commands._pages({"pages": [{"filename": str(i)} for i in range(20)]},
                        "1-20", 12)


# ── Changing ──────────────────────────────────────────────────────────────────

def test_changes_are_kept_with_their_reason(book):
    said = commands.change_step(str(book), "2", "crop",
                                values={"crop_box": [50, 70, 370, 530]},
                                why="the last line was cut off")
    assert "crop_box=[50, 70, 370, 530]" in said and "In Review: no" in said
    page = books.read_book(book)["pages"][1]
    assert page["transforms"]["crop"]["manual_override"] is True
    commands.change_step(str(book), "2", "crop", automatic=True, why="undo")
    assert books.read_book(book)["pages"][1]["transforms"]["crop"][
        "manual_override"] is False
    commands.mark_blank(str(book), "1,3", why="only show-through")
    commands.mark_blank(str(book), "3", why="a line of print", undo=True)
    assert [p["is_blank"] for p in books.read_book(book)["pages"]] \
        == [True, False, False]
    commands.set_step(str(book), "ocr", enabled=True, why="searchable PDF")
    assert books.find_stage(books.read_book(book), "ocr")["enabled"] is True

    kept = journal.entries(book)
    assert [e["why"] for e in kept] == [
        "the last line was cut off", "undo", "only show-through",
        "a line of print", "searchable PDF"]
    assert kept[0]["pages"] == ["s1.png"] and kept[0]["by"] == lock.holder_name
    assert "p.2, crop: set crop_box to [50, 70, 370, 530]" \
        in commands.journal(str(book))


@pytest.mark.parametrize("arguments", [
    {},                                                 # nothing to do
    {"values": {"crop_box": BOX}, "automatic": True},   # two things
    {"values": {"crop_box": [1, 2, 3]}},
    {"values": {"crop_box": [300, 80, 60, 520]}},       # left after right
    {"values": {"crop_box": "60,80"}},
    {"values": {"box": BOX}},
    {"tool": "no_such_tool"},
    {"values": {"crop_box": BOX}, "why": " "},          # no reason
])
def test_what_makes_no_sense_changes_nothing(book, arguments):
    before = books.read_book(book)
    with pytest.raises(commands.Refused):
        commands.change_step(str(book), "1", "crop",
                             **{"why": "a reason", **arguments})
    assert books.read_book(book) == before and not journal.entries(book)


def test_numbers_are_kept_in_their_range(book):
    with pytest.raises(commands.Refused, match="from -20 to 20"):
        commands.change_step(str(book), "1", "deskew", why="tilted",
                             values={"skew_angle_degrees": 90})


def test_duplicate_scans_are_for_the_user(book):
    """Accepting them would drop or double a page without anyone noticing."""
    _put_in_review(book, duplicate_of=0)
    with pytest.raises(commands.Refused, match="for the user to decide"):
        commands.accept(str(book), "2", why="looks fine")
    assert not books.read_book(book)["pages"][1]["reviewed"]


def test_a_blank_page_can_still_be_in_review(book):
    _put_in_review(book)
    said = commands.mark_blank(str(book), "1-2", why="show-through")
    assert said.endswith("Still in Review: p.2 (order unconfirmed)")


def test_accepting_can_be_taken_back(book):
    _put_in_review(book)
    commands.accept(str(book), "2", why="title page")
    with pytest.raises(commands.Refused, match="not in Review"):
        commands.accept(str(book), "2", why="again")
    commands.accept(str(book), "2", why="not sure after all", undo=True)
    assert "p.2  s1.png" in commands.status(str(book))


# ── Exporting ─────────────────────────────────────────────────────────────────

def _wait() -> str:
    for _ in range(600):
        running, text = commands.job()
        if not running:
            return text
        time.sleep(0.1)
    raise AssertionError("still running")


def test_no_export_while_a_page_is_in_review(book):
    _put_in_review(book)
    with pytest.raises(commands.Refused, match="waiting in Review: p.2"):
        commands.export(str(book), "pdf")
    commands.accept(str(book), "2", why="a picture")
    commands.export(str(book), "pdf")
    assert _wait().startswith("Exported to")
    file = book / "My Book.pdf"
    before = file.read_bytes()

    with pytest.raises(commands.Refused, match="exists already"):
        commands.export(str(book), "pdf")
    with pytest.raises(commands.Refused, match="Unknown settings: dpi"):
        commands.export(str(book), "pdf", settings={"dpi": 3}, overwrite=True)
    assert file.read_bytes() == before
    commands.export(str(book), "pdf", overwrite=True)
    assert _wait().startswith("Exported to")


# ── Which commits came since ──────────────────────────────────────────────────

def test_changes_since_a_book_was_processed(book):
    head = subprocess.run(["git", "rev-parse", "HEAD~2", "HEAD~1", "HEAD"],
                          cwd=ROOT, capture_output=True, text=True).stdout.split()
    cache = ImageCache(book / ".unshelve")
    for i, commit in enumerate((head[0][:12] + "-dirty", head[1][:12], head[2][:12])):
        cache.save_transforms(f"s{i}.png", {"crop": {"params": {"a": 1}}},
                              commit=commit)
    text = commands.changes(str(book))
    assert "2 commit(s) since" in text and "uncommitted" in text
    assert "Files: " in text and "Co-Authored-By" not in text
    cache.save_transforms("s0.png", {"crop": {"params": {"a": 1}}}, commit="f" * 12)
    with pytest.raises(commands.Refused, match="Not in this repository"):
        commands.changes(str(book))


# ── The command line ──────────────────────────────────────────────────────────

def test_command_line(book, capsys):
    assert cli.main(["change_step", str(book), "2", "crop", "--values",
                     "crop_box=50,70,370,530", "--why", "cut off"]) == 0
    assert books.read_book(book)["pages"][1]["transforms"]["crop"]["params"][
        "crop_box"] == [50, 70, 370, 530]
    assert cli.main(["look", str(book), "2", "--region", "0,0,200,200"]) == 0
    out = capsys.readouterr().out
    picture = Path(out.split("Picture: ")[1].strip())
    assert picture.parent == book / ".unshelve" / "views" and picture.exists()

    assert cli.main(["set-step", str(book), "ocr", "--no-enabled",
                     "--why", "pictures only"]) == 0
    assert books.find_stage(books.read_book(book), "ocr")["enabled"] is False
    assert cli.main(["export", str(book), "pdf", "--settings",
                     "colour_mode=Greyscale"]) == 0
    assert "Exported to" in capsys.readouterr().out
    assert cli.main(["export", str(book), "pdf"]) == 1
    assert "exists already" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["accept", str(book), "2"])        # no reason given


def test_the_journal_tells_agents_from_people(monkeypatch):
    for name in ("UNSHELVE_BY", "AI_AGENT", "CLAUDECODE"):
        monkeypatch.delenv(name, raising=False)
    assert cli._who() == "the command line"
    monkeypatch.setenv("CLAUDECODE", "1")
    assert cli._who() == "a coding agent (Claude Code)"
    monkeypatch.setenv("UNSHELVE_BY", "my script")
    assert cli._who() == "my script"


def test_a_run_names_the_other_pages_it_moved(monkeypatch):
    import runtime
    state = runtime._fresh_state(
        scope="x", total=0, positions={0: 0, 1: 1, 5: 2}, blank={0},
        transforms={5: {"margin": {"params": {"pad_px": [1] * 4}}}})
    runtime._handle_message(state, {"type": "margin_pages", "results": [
        {"index": 5, "pad_px": [2] * 4}]})
    monkeypatch.setattr(runtime, "_pipeline_state", state)
    monkeypatch.setattr(commands, "_last_job", "processing")
    assert "New margins, to match the rest of the book, on p.3" \
        in commands.job()[1]
    state["total"] = 2      # every page was processed: not worth a list
    assert "margins" not in commands.job()[1]


def test_the_guide_names_only_what_exists():
    import re
    text = commands.guide()
    names = {f.__name__ for f in commands.TOOLS + commands.JOB_TOOLS}
    known = names | {"before_crop", "crop_box", "pad_px", "jpgs", "ocr",
                     "region", "project.unshelve.json", "lines", "line", "ask",
                     "pages",
                     "unshelve <command> --help"}
    for line in re.findall(r"^    unshelve (.+)$", text, re.M):
        cli.build_parser().parse_args(shlex.split(line.replace("\\", "/")))
    assert set(re.findall(r"`([^`]+)`", text)) <= known
    from pipeline.book import review
    source = Path(review.__file__).read_text("utf-8")
    table = text.split("## Reasons for Review")[1].split("##")[0]
    for reason in re.findall(r'"((?:check|unusual|possible|uncertain|breaks|'
                             r'order|not)\s[a-z ]+)"', source):
        assert reason in table, reason


# ── The MCP server ────────────────────────────────────────────────────────────

def _text(result) -> str:
    return "\n".join(c.text for c in result.content if c.type == "text")


def test_mcp_session(raw, tmp_path):
    """As an agent has it: over stdin and stdout, started in another folder."""
    import anyio
    from mcp import Client, StdioServerParameters

    async def session():
        async with Client(StdioServerParameters(
                command=sys.executable, args=[str(ROOT / "mcp_server.py")],
                cwd=str(tmp_path))) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == {f.__name__ for f in
                                  commands.TOOLS + commands.JOB_TOOLS}
            assert "ctx" not in tools["look"].input_schema["properties"]
            assert set(tools["mark_blank"].input_schema["required"]) \
                == {"book", "pages", "why"}
            assert tools["status"].annotations.read_only_hint is True

            args = {"book": str(raw)}
            assert "3 still to process" in _text(
                await client.call_tool("status", args))
            shot = await client.call_tool(
                "look", {**args, "page": "1", "view": "scan"})
            assert [c.type for c in shot.content] == ["text", "image"]
            refused = await client.call_tool("export", {**args, "format": "pdf"})
            assert refused.is_error and "still to be processed" in _text(refused)
            await client.call_tool("mark_blank",
                                   {**args, "pages": "1", "why": "empty"})
    anyio.run(session)
    assert books.read_book(raw)["pages"][0]["is_blank"] is True
    assert journal.entries(raw)[0]["by"].startswith("a coding agent (")


def test_new_code_is_used_from_the_next_call_on(raw, monkeypatch):
    """An agent that repairs unshelve goes on with the repaired version, but
    a run under way isn't cut off for it."""
    import anyio
    import mcp_server
    from mcp.server.mcpserver.exceptions import ToolError

    def pid(worker) -> int:
        return next(iter(worker._pool._processes))

    async def calls():
        worker = mcp_server.Worker()
        try:
            await worker.call("journal", book=str(raw))
            first = pid(worker)
            with pytest.raises(ToolError, match="no p.9"):
                await worker.call("page_info", book=str(raw), page="9")
            assert pid(worker) == first
            monkeypatch.setattr(mcp_server, "source_stamp", lambda: 1)
            await worker.call("journal", book=str(raw))
            second = pid(worker)
            assert second != first

            monkeypatch.setattr(mcp_server, "source_stamp", lambda: 2)
            await worker.call("process", book=str(raw))     # new code: a third
            third = pid(worker)
            assert third != second
            monkeypatch.setattr(mcp_server, "source_stamp", lambda: 3)
            assert (await worker.call("job"))[0] is True
            assert pid(worker) == third
            await worker.call("stop")
            while (await worker.call("job"))[0]:
                assert pid(worker) == third
                await anyio.sleep(0.2)
        finally:
            await anyio.to_thread.run_sync(worker._pool.shutdown)
    anyio.run(calls)


# ── In the web app ────────────────────────────────────────────────────────────

_OUTSIDE = """
import sys
from agent import commands
commands.mark_blank(sys.argv[1], "1", why="empty")
"""


def _elsewhere(folder) -> None:
    subprocess.run([sys.executable, "-c", _OUTSIDE, str(folder)], cwd=ROOT,
                   check=True)


def test_the_app_shows_what_others_change(book, monkeypatch):
    import runtime
    from callbacks.watch_callbacks import cb_show_outside_changes, cb_watch
    monkeypatch.setattr(runtime, "_open_book", {"input_dir": None, "ui": None})
    with pytest.raises(PreventUpdate):      # no book open
        cb_watch(1, None, {}, "")
    folder = books.open_book(book)["input_dir"]
    runtime.remember_open_book(folder)
    shown, _ = cb_watch(1, None, {}, "")
    with pytest.raises(PreventUpdate):
        cb_show_outside_changes(shown)
    books.set_blank(folder, ["s2.png"], True)       # by the app itself
    with pytest.raises(PreventUpdate):
        cb_watch(2, shown, {}, "")

    _elsewhere(book)
    with pytest.raises(PreventUpdate):      # a run reports for itself
        cb_watch(3, shown, {"running": True}, "")
    with lock.book_lock(folder, "changing a page"), \
            pytest.raises(PreventUpdate):
        cb_watch(3, shown, {}, "")
    books.set_blank(folder, ["s2.png"], False)      # must not hide it
    news, _ = cb_watch(4, shown, {}, "")
    project, toast = cb_show_outside_changes(news)
    assert [p["is_blank"] for p in project["pages"]] == [True, False, False]
    assert "outside the app" in toast[0].children
    with pytest.raises(PreventUpdate):
        cb_watch(5, news, {}, "")
    # After a refresh the page is up to date already
    again, _ = cb_watch(6, None, {}, "")
    assert cb_show_outside_changes(again)[1] is no_update


def test_the_app_says_when_its_code_is_old(monkeypatch):
    from callbacks import watch_callbacks
    from version import source_stamp
    monkeypatch.setattr(watch_callbacks, "started_with", source_stamp())
    with pytest.raises(PreventUpdate):
        watch_callbacks.cb_watch(1, None, {"running": True}, "")
    monkeypatch.setattr(watch_callbacks, "started_with", 1)
    news, notice = watch_callbacks.cb_watch(1, None, {"running": True}, "")
    assert news is no_update and "Restart" in notice


# ── What a killed process leaves behind ───────────────────────────────────────

_PARENT = """
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pipeline.runner import end_with_parent
import os
if __name__ == "__main__":
    pool = ProcessPoolExecutor(1, initializer=end_with_parent)
    print(pool.submit(os.getpid).result(), flush=True)
    time.sleep(60)
"""


def test_workers_end_with_a_killed_parent(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(_PARENT, encoding="utf-8")
    parent = subprocess.Popen([sys.executable, str(script)], text=True,
                              stdout=subprocess.PIPE,
                              env={**os.environ, "PYTHONPATH": str(ROOT)})
    worker = int(parent.stdout.readline())
    assert _alive(worker)
    parent.kill()
    parent.wait()
    end = time.monotonic() + 15
    while _alive(worker) and time.monotonic() < end:
        time.sleep(0.1)
    assert not _alive(worker)


def _alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                         capture_output=True, text=True).stdout
    return str(pid) in out


def test_an_image_cut_short_does_not_count(tmp_path, monkeypatch):
    cache = ImageCache(tmp_path / ".unshelve")

    def cut_short(self, target, *args, **kwargs):
        Path(target).write_bytes(b"half")
        raise KeyboardInterrupt
    monkeypatch.setattr(Image.Image, "save", cut_short)
    with pytest.raises(KeyboardInterrupt):
        cache.save_processed("a.png", _printed_page())
    assert not cache.processed_path("a.png").exists()
