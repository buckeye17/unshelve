"""Choosing the tools and settings of a whole book: the recipe in the project
file (pipeline.recipe), the sample pages, trials, and the setup in a run of
unshelve's own agent. The models only follow a script."""
from __future__ import annotations

import io
from concurrent.futures import Future

import numpy as np
import pytest
from PIL import Image

import cli
from agent import book_run, commands, costs, jobs
from agent.book_run import Done, choose, cost_of_setup, forecast
from agent.chat import Call, ModelError
from agent.jobs import CLEAN, FLAGGED, SETUP
from agent.toolbox import Toolbox, as_tool
from pipeline import recipe, runner
from pipeline.book import samples
from pipeline.registry import REGISTRY
from store import book as books
from store import issues, journal, lock
from store.project import Project
from tests.test_agent_tools import _put_in_review, book, raw  # noqa: F401
from tests.test_own_agent import OPUS, SONNET, _run, home, read  # noqa: F401


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(lock, "holder_name", "a coding agent (Test)")


@pytest.fixture
def here(monkeypatch):
    """Trials without processes of their own, which take seconds to start."""
    def run(worker, args_list, cancel, on_done):
        for args in args_list:
            future = Future()
            future.set_result(worker(args))
            on_done(args, future)
    monkeypatch.setattr(runner, "_run_in_pool", run)


def _step(folder, stage: str) -> dict:
    return books.find_stage(books.read_book(folder), stage)


def _size(picture) -> tuple[int, int]:
    return Image.open(io.BytesIO(picture.jpeg)).size


# ── What there is to choose ───────────────────────────────────────────────────

def test_every_choice_is_explained_and_has_limits():
    for stage in REGISTRY:
        if stage == "dewarp":       # its only tool is a stand-in
            assert not recipe.tools_for(stage)
            continue
        assert recipe.tools_for(stage)[0]["name"] \
            == recipe.standard_tool(stage)
        for tool in recipe.tools_for(stage):
            for spec in recipe.settings_for(tool):
                assert recipe.values(spec)
                recipe.check(stage, tool["name"],
                             {spec["name"]: spec["default"]})


@pytest.mark.parametrize("stage, tool, settings", [
    ("crop", "manual_crop", {}),            # one box for all pages
    ("crop", "cover_crop", {}),
    ("binarize", "auto_binarize", {"window_size": 5000}),
    ("binarize", "auto_binarize", {"window_size": True}),
    ("binarize", "auto_binarize", {"preserve_highlights": 1}),
    ("binarize", "auto_binarize", {"crop_box": [1, 2, 3, 4]}),
    ("ocr", "easyocr_tool", {"lang": "xx"})])
def test_what_makes_no_sense_for_a_book_is_refused(stage, tool, settings):
    with pytest.raises(recipe.NotForBooks):
        recipe.check(stage, tool, settings)


# ── The recipe in the project file ────────────────────────────────────────────

def test_a_choice_says_who_when_and_why(raw, agent):
    commands.set_step(str(raw), "binarize", settings={"window_size": 101},
                      why="The chapter numbers came out hollow on p.2")
    [shown] = [s for s in recipe.describe(books.read_book(raw))
               if s["stage"] == "binarize"]
    assert shown["settings"] == [{"name": "window_size", "value": 101,
                                  "label": shown["settings"][0]["label"]}]
    assert not shown["standard"] and shown["on"]
    choice = shown["choice"]
    assert choice["by"] == "a coding agent (Test)" and not choice["by_user"]
    assert "hollow" in choice["why"] and choice["at"][:2] == "20"
    assert "hollow" in journal.entries(raw)[-1]["why"]
    text = commands.steps(str(raw))
    assert "binarize: auto_binarize, window_size=101" in text
    assert "hollow" in text
    others = [s for s in recipe.describe(books.read_book(raw))
              if s["stage"] != "binarize"]
    assert all(s["standard"] and s["choice"] is None for s in others)


def test_settings_reach_the_tool_on_every_page(raw, agent):
    commands.set_step(str(raw), "crop", settings={"margin_px": 20}, why="x")
    image = np.array(Image.open(raw / "jpgs" / "s0.png"))
    with_20 = runner.run_stage(image, _step(raw, "crop"))[1]["params"]
    usual = runner.run_stage(image, {**_step(raw, "crop"),
                                     "params": {}})[1]["params"]
    assert usual["crop_box"][0] - with_20["crop_box"][0] == 20


def test_settings_add_up_and_go_with_their_tool(raw, agent):
    folder = str(raw)
    commands.set_step(folder, "binarize", settings={"window_size": 101},
                      why="x")
    commands.set_step(folder, "binarize", settings={"midtone_limit_pct": 30},
                      why="x")
    assert _step(raw, "binarize")["params"] == {"window_size": 101,
                                                "midtone_limit_pct": 30}
    commands.set_step(folder, "binarize", settings={"window_size": None},
                      why="x")
    assert _step(raw, "binarize")["params"] == {"midtone_limit_pct": 30}
    commands.set_step(folder, "crop", settings={"margin_px": 9}, why="x")
    commands.set_step(folder, "crop", tool="text_region_crop", why="x")
    assert _step(raw, "crop")["params"] == {}
    commands.set_step(folder, "crop", standard=True, why="No better")
    assert recipe.is_standard(_step(raw, "crop"))
    with pytest.raises(commands.Refused):
        commands.set_step(folder, "crop", standard=True, tool="x", why="x")
    with pytest.raises(recipe.NotForBooks):
        commands.set_step(folder, "crop", tool="manual_crop", why="x")


def test_the_margins_of_the_book_outlive_another_tool(raw):
    books.set_margin_design(raw, {"width": 5})
    books.set_stage_tool(raw, "margin", "reconstruct_margins")
    books.standard_stage(raw, "margin")
    cfg = _step(raw, "margin")
    assert cfg["params"]["book_design"] == {"width": 5}
    assert recipe.is_standard(cfg) and recipe.settings_of(cfg) == {}


def test_what_the_user_has_chosen_stays(raw, agent, monkeypatch):
    folder = str(raw)
    monkeypatch.setattr(lock, "holder_name", "the web app")
    books.set_stage_enabled(raw, "enhance", False)
    books.set_stages(raw, {}, {"scale": {"target_width_px": 900}})
    monkeypatch.setattr(lock, "holder_name", "a coding agent (Test)")
    for step in ("enhance", "scale"):
        with pytest.raises(commands.Refused, match="The user has chosen"):
            commands.set_step(folder, step, enabled=True, why="x")
    assert commands.steps(folder).count("The user wants it so") == 2
    commands.set_step(folder, "enhance", enabled=True, why="They said so",
                      asked=True)
    choice = _step(raw, "enhance")["choice"]
    assert choice["by_user"] and choice["by"] == "a coding agent (Test)"
    # What the Settings panel saves unchanged is no choice
    assert _step(raw, "crop")["choice"] is None


def test_turning_the_text_on_is_nobodys_choice_of_a_tool(raw, agent,
                                                         monkeypatch):
    monkeypatch.setattr(lock, "holder_name", "the web app")
    books.set_stage_enabled(raw, "ocr", False)
    monkeypatch.setattr(lock, "holder_name", "a coding agent (Test)")
    commands.set_step(str(raw), "ocr", enabled=True, why="An EPUB")
    commands.set_step(str(raw), "ocr", tool="easyocr_tool",
                      settings={"lang": "ko"}, why="Korean")
    assert _step(raw, "ocr")["enabled"]


def test_a_step_changed_before_choices_were_recorded_is_the_users(raw):
    with books.change(raw) as project:
        books.find_stage(project, "deskew")["enabled"] = False
        books.find_stage(project, "ocr")["enabled"] = True
    assert recipe.is_users(_step(raw, "deskew"))
    assert not recipe.is_users(_step(raw, "ocr"))
    assert not recipe.is_users(_step(raw, "crop"))


def test_a_project_file_of_before_still_opens(raw):
    old = books.read_book(raw)
    for name in ("setup", "faults"):
        old.pop(name)
    for cfg in old["stage_configs"]:
        cfg.pop("choice")
    project = Project(**old)
    assert project.setup is None and project.faults == []
    assert project.stage_configs[0].choice is None


def test_the_setup_and_faults_are_recorded(raw, agent):
    folder = str(raw)
    assert "Not set up" in commands.status(folder)
    commands.finish_setup(folder, "1,3", why="A plain book")
    commands.report_fault(folder, "crop", "1-2", saw="Cuts off the numbers")
    commands.report_fault(folder, "crop", "1-3", saw="Cuts off all numbers")
    commands.report_fault(folder, "crop", "1", saw="And a title")
    project = books.read_book(raw)
    assert project["setup"]["pages"] == ["s0.png", "s2.png"]
    assert project["setup"]["by"] == "a coding agent (Test)"
    assert [f["saw"] for f in project["faults"]] \
        == ["Cuts off all numbers", "And a title"]
    text = commands.status(folder)
    assert "A plain book" in text and "crop on p.1, p.2, p.3: Cuts" in text


# ── Sample pages ──────────────────────────────────────────────────────────────

def _scan(lines=35, empty=0.08, wide=0.9, ragged=0.1, foot=1.0, grey=0.0,
          light=225.0) -> samples.Scan:
    return samples.Scan(lines, empty, wide, ragged, foot, grey, light)


def test_the_samples_have_every_kind_of_page():
    seen = {i: _scan() for i in range(2, 250)}
    seen[5] = _scan(wide=0.5, ragged=0.3)
    seen.update({i: _scan(empty=0.25) for i in (30, 80, 140, 200)})
    seen[100] = _scan(foot=0.7)
    seen[120] = _scan(lines=3, grey=0.6)
    seen[245] = _scan(wide=0.5, ragged=0.35)
    chosen = samples.choose(seen)
    assert len(chosen) == samples.MOST
    assert {5, 30, 80, 140, 200, 100, 120, 245} <= set(chosen)
    assert "an ordinary page" in chosen.values()
    assert samples.choose({1: _scan(), 2: _scan()}) \
        == dict.fromkeys((1, 2), "every page there is")
    assert len(samples.choose({i: _scan(lines=0) for i in range(40)})) == 12


def test_a_scan_is_measured_by_its_print():
    page = np.full((900, 640), 235, np.uint8)
    for y in range(250, 800, 20):
        for x in range(80, 560, 12):
            page[y:y + 7, x:x + 5] = 30
    low = samples.measure(page)
    assert low.lines == 28 and low.empty > 0.25 and low.grey < 0.05
    for y in range(50, 250, 20):
        for x in range(80, 560, 12):
            page[y:y + 7, x:x + 5] = 30
    assert samples.measure(page).empty < 0.1
    page[200:700, 100:540] = 110
    assert samples.measure(page).grey > 0.5
    assert samples.measure(np.full((900, 640), 235, np.uint8)).lines == 0


# ── Trials ────────────────────────────────────────────────────────────────────

def _files(folder) -> dict:
    return {p: p.stat().st_mtime_ns for p in folder.rglob("*") if p.is_file()
            and not p.name.startswith("journal") and "lock" not in p.name}


def test_a_trial_shows_the_difference_and_saves_nothing(raw, agent, here):
    commands.status(str(raw))
    before = _files(raw)
    shown = commands.sample(str(raw))
    assert "p.1, every page there is: crop box [" in shown.text
    assert _size(shown)[0] > 1000
    tried = commands.try_step(str(raw), "1-3", "crop",
                              settings={"margin_px": 20})
    assert "trial tight_text_crop, margin_px=20" in tried.text
    assert tried.text.count("crop_box [") == 3
    same = commands.try_step(str(raw), "1", "crop",
                             settings={"margin_px": 0})
    assert "p.1: no difference" in same.text
    assert _files(raw) == before


def test_a_trial_of_the_print_is_a_close_up(raw, agent, here):
    page = np.full((900, 700, 3), 235, np.uint8)
    for y in range(80, 800, 30):
        page[y:y + 10, 60:600] = 30
    page[80:200, 60:180] = 140       # a large grey letter
    Image.fromarray(page).save(raw / "jpgs" / "s0.png")
    tried = commands.try_step(str(raw), "1", "binarize",
                              settings={"window_size": 11})
    assert "of the page differs" in tried.text
    assert _size(tried)[0] > 1000


def test_a_page_with_its_own_values_shows_the_trial_too(raw, agent, here):
    with books.change(raw) as project:
        project["pages"][0]["transforms"] = {"crop": {
            "tool": "tight_text_crop", "manual_override": True,
            "params": {"crop_box": [0, 0, 300, 300]}}}
    assert "[0, 0, 300, 300]" in commands.sample(str(raw), "1").text
    assert "[0, 0, 300, 300]" not in commands.try_step(
        str(raw), "1", "crop", settings={"margin_px": 9}).text


def test_what_can_not_be_tried(raw, agent):
    for arguments in ({"step": "ocr", "enabled": True},
                      {"step": "crop"},
                      {"step": "crop", "tool": "manual_crop"},
                      {"step": "nonsense", "enabled": False}):
        with pytest.raises(commands.EXPECTED):
            commands.try_step(str(raw), "1", **arguments)
    with pytest.raises(commands.Refused):
        commands.try_step(str(raw), "9", "crop", enabled=False)


def test_a_trial_in_processes_of_its_own_from_the_command_line(raw, tmp_path,
                                                               capsys):
    out = tmp_path / "t.jpg"
    assert cli.main(["try-step", str(raw), "1,2", "crop", "--settings",
                     "margin_px=20", "--out", str(out)]) == 0
    assert out.exists() and "crop_box" in capsys.readouterr().out
    assert cli.main(["set-step", str(raw), "crop", "--settings",
                     "margin_px=20", "--why", "Shaved"]) == 0
    assert _step(raw, "crop")["params"] == {"margin_px": 20}
    # At the command line it is the user who chooses, unless an agent runs it
    choice = _step(raw, "crop")["choice"]
    assert choice["by_user"] == (choice["by"] == "the command line")


# ── The setup in a run ────────────────────────────────────────────────────────

@pytest.fixture
def new(read, here, monkeypatch):
    """A book that is not processed, as far as a run can tell, until it has
    been told to. Returns the folder and the runs of the processing."""
    runs: list[bool] = []

    def process(folder, say, follow=None, *, every_page=False):
        runs.append(every_page)
    monkeypatch.setattr(book_run, "process", process)
    monkeypatch.setattr(book_run, "_unfinished", lambda project: not runs)
    monkeypatch.setattr(book_run, "_LEAST_FOR_SETUP", 3)
    return read, runs


def _setup_script(*steps):
    """Those steps in the setup, and nothing to do elsewhere."""
    def model(chat):
        if "is to be set up" in chat.text and chat.steps < len(steps):
            return steps[chat.steps]
        return "Fine."
    return model


HOLLOW = ("set_step", {"step": "binarize", "settings": {"window_size": 101},
                       "why": "Hollow numbers on p.2"})
DONE = ("finish_setup", {"pages": "1-3", "why": "Large grey numbers"})


def test_a_book_is_set_up_once_before_it_is_processed(new):
    folder, runs = new
    chats = []
    result, said = _run(folder, _setup_script(
        [("try_step", {"pages": "1-3", "step": "binarize",
                       "settings": {"window_size": 101}})],
        [HOLLOW], [DONE]), chats, limit=5)
    assert result.paused is None and runs == [True]
    first = chats[0]
    assert "binarize: auto_binarize" in first.text      # the steps
    assert any(isinstance(part, bytes) for part in first.parts)
    assert "Setting up a book" in first.instructions
    assert _step(folder, "binarize")["params"] == {"window_size": 101}
    assert _step(folder, "binarize")["choice"]["by"] \
        == f"unshelve's agent ({OPUS})"
    setup = books.read_book(folder)["setup"]
    assert setup["why"] == "Large grey numbers" and len(setup["pages"]) == 3
    assert len(result.by_kind[SETUP]) == 1 and len(result.by_kind[CLEAN]) == 3
    assert result.spent == pytest.approx(costs.spent_in_month())
    assert "Setup: Fine." in said

    chats.clear()
    again, _ = _run(folder, _setup_script(), chats, limit=5)
    assert again.spent == 0 and not chats and runs == [True]


def test_the_standard_may_do(new):
    folder, runs = new
    _run(folder, _setup_script([DONE]), limit=5)
    assert runs == [False]          # only what has no result
    assert all(recipe.is_standard(cfg) for cfg
               in books.read_book(folder)["stage_configs"])


def test_a_setup_that_does_not_get_done_is_not_repeated(new):
    folder, runs = new
    result, said = _run(folder, lambda chat: "Fine.", limit=5)
    assert result.paused is None and "Not finished" in said
    project = books.read_book(folder)
    assert "did not get done" in project["setup"]["why"]
    assert not project["issues"]
    chats = []
    _run(folder, lambda chat: "Fine.", chats, limit=5)
    assert not [c for c in chats if "is to be set up" in c.text]


def test_a_setup_without_a_connection_is_tried_again(new):
    folder, runs = new
    result, said = _run(folder, lambda chat: ModelError("No connection."),
                        limit=5)
    assert "No connection" in result.paused and runs == []
    assert books.read_book(folder)["setup"] is None
    result, _ = _run(folder, _setup_script([DONE]), limit=5)
    assert result.paused is None and len(result.by_kind[SETUP]) == 1


def test_a_run_that_is_cut_off_still_processes_every_page(new, monkeypatch):
    folder, runs = new
    working = book_run.process

    def cut_off(*args, **options):
        raise book_run.Stopped
    monkeypatch.setattr(book_run, "process", cut_off)
    with pytest.raises(book_run.Stopped):
        _run(folder, _setup_script([HOLLOW], [DONE]), limit=5)
    monkeypatch.setattr(book_run, "process", working)
    _run(folder, _setup_script(), limit=5)
    assert runs == [True]


def test_the_setup_leaves_the_users_choices_alone(new, monkeypatch):
    folder, _ = new
    monkeypatch.setattr(lock, "holder_name", "the web app")
    books.set_stage_enabled(folder, "binarize", False)
    monkeypatch.setattr(lock, "holder_name", "another unshelve process")
    chats = []
    _run(folder, _setup_script([HOLLOW], [DONE]), chats, limit=5)
    assert "The user has chosen" in chats[0].said[0][0].parts[0]
    assert not _step(folder, "binarize")["enabled"]
    assert "asked" not in as_tool(commands.set_step).schema["properties"]
    answer = Toolbox(str(folder), [commands.set_step]).use(
        Call("a", "set_step", {**HOLLOW[1], "asked": True}))
    assert answer.wrong


@pytest.mark.parametrize("why_not", ["small", "reviewed", "begun"])
def test_when_a_book_is_not_set_up(new, monkeypatch, why_not):
    folder, _ = new
    if why_not == "small":
        monkeypatch.setattr(book_run, "_LEAST_FOR_SETUP", 4)
    elif why_not == "reviewed":
        with books.change(folder) as project:
            project["pages"][0]["reviewed"] = ["check crop"]
    else:
        Done(str(folder)).add(CLEAN, "s0.png", "x")
    chats = []
    _run(folder, lambda chat: "Fine.", chats, limit=5)
    assert chats and not [c for c in chats if "is to be set up" in c.text]


def test_a_book_made_anew_is_set_up(new, monkeypatch):
    folder, runs = new
    runs.append(False)          # it is processed
    Done(str(folder)).add(CLEAN, "s0.png", "x")
    monkeypatch.setattr(book_run, "_made_by_older_code", lambda project: 3)
    _run(folder, _setup_script([DONE]), limit=5, renew=True)
    assert books.read_book(folder)["setup"] and runs == [False, True]


def test_the_model_for_review_sets_up_the_book_and_is_in_the_forecast():
    engines = choose(None, "medium")
    assert engines[SETUP] == engines[FLAGGED] != engines[CLEAN]
    assert choose(SONNET, "medium")[SETUP].price.model == SONNET
    own = choose(SONNET, "medium", {SETUP: (OPUS, "low")})
    assert own[SETUP].price.model == OPUS and own[FLAGGED].effort == "medium"
    assert 0.2 < cost_of_setup(choose(OPUS, "medium"), 280) < 0.5
    assert cost_of_setup(engines, 5) == 0
    from tests.test_own_agent import _measure
    _measure(flagged=0.1, clean=0.04)
    engines = choose(OPUS, "medium")
    assert forecast(100, engines, False, False) == pytest.approx(
        0.1 * 6 + 0.04 * 94 + cost_of_setup(engines, 100))


# ── The same fault on several pages ───────────────────────────────────────────

@pytest.fixture
def faulty(read, here, monkeypatch):
    """Three pages in Review, where three with the same change are enough."""
    runs: list[bool] = []

    def process(folder, say, follow=None, *, every_page=False):
        runs.append(every_page)
    monkeypatch.setattr(book_run, "process", process)
    monkeypatch.setattr(book_run, "_unfinished", lambda project: False)
    monkeypatch.setattr(book_run, "_RECURRING", 3)
    for i in range(3):
        _put_in_review(read, f"s{i}.png")
    return read, runs


def _repairs(*then):
    """Widens the crop of every page once, and does *then* when asked for the
    common cause."""
    widened = set()

    def model(chat):
        if "a fault in common" in chat.text:
            return then[chat.steps] if chat.steps < len(then) else "Done."
        page = chat.text.split("p.")[1][0]
        if page not in widened:
            widened.add(page)
            return [("change_step", {
                "page": page, "step": "crop", "why": "The number is cut off",
                "values": {"crop_box": [50, 60, 370, 530]}})]
        return "Fine."
    return model


def _own_crops(folder) -> int:
    from store.project import page_overrides
    return sum("crop" in page_overrides(p["transforms"])
               for p in books.read_book(folder)["pages"])


def test_a_fault_on_several_pages_is_cured_for_the_book(faulty):
    folder, runs = faulty
    chats = []
    result, said = _run(folder, _repairs(
        [("set_step", {"step": "crop", "settings": {"margin_px": 20},
                       "why": "Numbers cut off on p.1-3"})]), chats, limit=9)
    assert result.paused is None and runs[0] is True
    [asked] = [c for c in chats if "a fault in common" in c.text]
    assert asked.text.count("The number is cut off") == 3
    assert "p.3" in asked.text and asked.instructions == \
        jobs.FAMILIES["setup"].instructions()
    assert _step(folder, "crop")["params"] == {"margin_px": 20}
    # The agent's own repairs give way to it
    assert _own_crops(folder) == 0
    assert "looking for a common cause" in said


def test_a_fault_that_nothing_cures_is_reported_once(faulty):
    folder, runs = faulty
    chats = []
    _run(folder, _repairs([("report_fault", {
        "step": "crop", "pages": "1-3", "saw": "Cuts off the numbers"})]),
        chats, limit=9)
    [fault] = books.read_book(folder)["faults"]
    assert fault["step"] == "crop" and len(fault["pages"]) == 3
    assert _own_crops(folder) == 3 and True not in runs
    assert len([c for c in chats if "a fault in common" in c.text]) == 1


def test_a_page_changed_by_the_user_since_does_not_count(faulty):
    from pipeline import edits
    folder, _ = faulty
    done = Done(str(folder))
    commands.change_step(str(folder), "1", "crop", why="x",
                         values={"crop_box": [50, 60, 370, 530]})
    project = books.read_book(folder)
    entry = project["pages"][0]["transforms"]["crop"]
    done.add("changed crop", "s0.png", book_run._by_hand(entry))
    assert book_run._changed_pages(project, done, "crop") == [1]
    edits.set_values(folder, "s0.png", "crop", {"crop_box": [5, 6, 370, 530]})
    assert book_run._changed_pages(books.read_book(folder), done, "crop") == []


def test_issues_on_several_pages_are_looked_at_together(faulty):
    folder, runs = faulty
    raised = set()

    def model(chat):
        if "a fault in common" in chat.text:
            return [[("set_step", {**HOLLOW[1]}), *(
                ("close_issue", {"issue": n, "why": "Cured for the book"})
                for n in (1, 2, 3))]][chat.steps] if not chat.steps \
                else "Done."
        page = chat.text.split("p.")[1][0]
        if page not in raised:
            raised.add(page)
            return [("raise_issue", {"page": page, "kind": "page",
                                     "saw": "Hollow", "recommends": "?"})]
        return "Fine."
    chats = []
    _run(folder, model, chats, limit=9)
    [asked] = [c for c in chats if "a fault in common" in c.text]
    assert asked.text.count("Hollow") >= 3
    waiting = issues.unsettled(books.read_book(folder))
    assert not {1, 2, 3} & {issue["id"] for issue in waiting}
    assert runs[0] is True
