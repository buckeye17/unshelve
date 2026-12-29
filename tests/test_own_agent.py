"""unshelve's own agent (agent.book_run and what it is built on), with models
that only follow a script: nothing here is sent to a provider."""
from __future__ import annotations

import io
import json

import anthropic
import httpx2
import pytest
from PIL import Image

from agent import (claude, commands, conversation, costs, jobs, own,
                   second_reading)
from agent.book_run import (DEFAULT_MODEL, Done, choose, estimate_cost,
                            measured, page_limits, run_book, spare_of,
                            work_left)
from agent.chat import (CALLS, CUT_OFF, DONE, REFUSED, Answer, Call,
                        ModelError, Reply, Tokens, open_chat)
from agent.costs import CostError, Limit, OverLimit, Spending
from agent.jobs import BOOK, CLEAN, FLAGGED, SETUP, TEXT
from agent.toolbox import Toolbox, as_tool
from store import issues, journal, lock
from store import book as books
from store.cache import ImageCache
from tests.test_agent_tools import _put_in_review, book, raw  # noqa: F401

OPUS, SONNET = "claude-opus-5-6", "claude-sonnet-5-6"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSHELVE_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


# ── A model that follows a script ─────────────────────────────────────────────

class FakeChat:
    """Its answers come from *script*: a list with one entry per step, or a
    function of the chat that gives the next one. An entry is a text (it is
    done), a list of (tool, arguments), or a Reply."""

    def __init__(self, script, *opened) -> None:
        self.script, self.steps, self.said = script, 0, []
        (self.provider, self.model, self.effort, self.instructions,
         self.tools, self.parts) = opened
        self.allowed: list[int] = []

    @property
    def text(self) -> str:
        return "\n".join(p for p in self.parts if isinstance(p, str))

    def count(self) -> int:
        return 5000

    def send(self, most_output: int) -> Reply:
        self.allowed.append(most_output)
        step = self.script(self) if callable(self.script) \
            else self.script[self.steps]
        self.steps += 1
        if isinstance(step, Exception):
            raise step.with_traceback(None)
        if isinstance(step, Reply):
            return step
        tokens = Tokens(written=5000, output=500)
        if isinstance(step, str):
            return Reply(DONE, step, [], tokens)
        return Reply(CALLS, "", [Call(f"c{i}", name, arguments) for
                                 i, (name, arguments) in enumerate(step)],
                     tokens)

    def answer(self, answers: list[Answer]) -> None:
        self.said.append(answers)

    def say(self, text: str) -> None:
        self.said.append(text)


def opener(script, chats: list | None = None):
    def open_it(*opened):
        chat = FakeChat(script, *opened)
        if chats is not None and chat.text != "Test":
            chats.append(chat)
        return chat
    return open_it


def spending(*limits: Limit) -> Spending:
    return Spending(costs.price_of(OPUS), "medium", list(limits))


def talk(script, book, limit=1.0, steps=5, left=lambda: None, of_run=None):
    chat = FakeChat(script, "fake", OPUS, "medium", "", [], ["Look"])
    outcome = conversation.converse(
        chat, Toolbox(str(book), [commands.page_info, commands.mark_blank],
                      {2}),
        of_run or spending(), {"book": "B", "job": "clean", "page": "s1.png"},
        Limit("this page", limit), steps, left)
    return chat, outcome


# ── Prices, the log and limits ────────────────────────────────────────────────

def test_a_call_costs_its_tokens_at_their_own_prices():
    price = costs.price_of(OPUS)
    assert price.cost(Tokens(1_000_000, 0, 0, 0)) == 4
    assert price.cost(Tokens(0, 1_000_000, 1_000_000, 100_000)) \
        == pytest.approx(5 + 0.2 + 2)


def test_a_long_request_has_its_own_prices():
    haiku = costs.price_of("claude-haiku-5-5")
    assert haiku.cost(Tokens(fresh=100_000)) == pytest.approx(0.01)
    assert haiku.cost(Tokens(fresh=60_000, read=60_000)) \
        == pytest.approx(0.03 + 0.003)


def test_a_model_without_a_price_is_refused():
    with pytest.raises(CostError, match="no price"):
        costs.price_of("claude-unknown")


def test_no_call_can_go_over_a_limit():
    """Whatever the counts are, the dearest outcome of a call that is allowed
    stays within every limit of the run."""
    for amount in (0.05, 0.1, 0.3, 1.0):
        for tokens in (1000, 5000, 9000):
            run = spending(Limit("this run", amount))
            try:
                while True:
                    allowed = run.most_output(tokens)
                    run.add(Tokens(written=tokens, output=allowed), {})
            except OverLimit as exc:
                assert exc.limit.name == "this run"
            assert run.total <= amount + 1e-9


def test_the_first_look_at_a_page_is_always_possible():
    page = Limit("this page", 0.001)
    run = spending(Limit("this run", 10))
    assert run.most_output(5000, 0, page) >= costs.LEAST_OUTPUT
    run.add(Tokens(written=5000, output=100), {}, page)
    with pytest.raises(OverLimit):
        run.most_output(5000, 5000, page)


def test_a_call_that_got_no_answer_counts_with_the_most_it_can_cost():
    run = spending()
    run.add_lost(1_000_000, 100_000, {"book": "B", "job": "clean"})
    assert run.total == costs.spent_in_month() == pytest.approx(7)
    [entry] = costs.logged()
    assert entry["cost"] == 0 and entry["maybe"] == pytest.approx(7)


def test_a_damaged_log_stops_the_agent():
    costs.log(cost=1.0)
    with open(costs.log_file(), "a") as fh:
        fh.write('{"at": "2026-')
    with pytest.raises(CostError, match="Line 2"):
        costs.spent_in_month()


def test_only_one_run_at_a_time():
    held = lock.acquire(costs.home(), "running the agent")
    held.hand_over()        # as if another program had it
    try:
        with pytest.raises(CostError, match="at work already"):
            with costs.only_run():
                pass
    finally:
        held.release()
    with costs.only_run():
        pass


# ── The tools ─────────────────────────────────────────────────────────────────

def test_every_tool_of_a_job_can_be_offered():
    for family in jobs.FAMILIES.values():
        for command in family.tools:
            tool = as_tool(command)
            assert "book" not in tool.schema["properties"]
            assert tool.schema["additionalProperties"] is False
            json.dumps(tool.schema)


def test_the_instructions_take_in_the_sections_of_the_guide():
    pages = jobs.FAMILIES["pages"].instructions()
    assert "duplicate scan" in pages and "crop_box" in pages
    assert "correct_text" in jobs.FAMILIES["text"].instructions()
    assert "set_outline" in jobs.FAMILIES["book"].instructions()


def test_a_tool_changes_only_the_page_of_the_job(book):
    box = Toolbox(str(book), [commands.mark_blank, commands.page_info,
                              commands.raise_issue], {2})
    for pages in ("1", "1-2", "s0.png"):
        answer = box.use(Call("a", "mark_blank", {"pages": pages, "why": "x"}))
        assert answer.wrong and "p.2" in answer.parts[0]
    assert not box.use(Call("a", "page_info", {"page": 1})).wrong
    assert not box.use(Call("a", "raise_issue", {
        "page": "1", "kind": "missing scan", "saw": "A gap",
        "recommends": "Scan it"})).wrong
    assert not box.use(Call("a", "mark_blank", {"pages": 2, "why": "x"})).wrong
    assert [p["is_blank"] for p in books.read_book(book)["pages"]] \
        == [False, True, False]


def test_what_goes_wrong_in_a_tool_is_an_answer(book, monkeypatch):
    box = Toolbox(str(book), [commands.page_info])
    assert "no tool" in box.use(Call("a", "export", {})).parts[0]
    assert "page" in box.use(Call("a", "page_info", {})).parts[0]
    assert "nonsense" in box.use(
        Call("a", "page_info", {"page": "1", "nonsense": 1})).parts[0]
    assert "no p.9" in box.use(Call("a", "page_info", {"page": "9"})).parts[0]
    assert not box.broken
    monkeypatch.setattr(commands, "_number", lambda page: 1 / 0)
    answer = box.use(Call("a", "page_info", {"page": "1"}))
    assert answer.wrong and "ZeroDivisionError" in box.broken[0]


# ── A conversation ────────────────────────────────────────────────────────────

def test_a_conversation_carries_out_the_calls(book):
    chat, outcome = talk([[("page_info", {"page": "2"})], "Fine."], book)
    assert outcome.ended == conversation.FINISHED
    assert outcome.text == "Fine." and outcome.steps == 2
    assert "s1.png" in chat.said[0][0].parts[0]
    assert outcome.cost == pytest.approx(sum(
        e["cost"] for e in costs.logged()))
    assert {e["page"] for e in costs.logged()} == {"s1.png"}


def test_a_model_that_forgot_something_is_told_once(book):
    chat, outcome = talk(["Done.", "Really."], book, left=lambda: "p.2 waits")
    assert "p.2 waits" in chat.said[0]
    assert "left to do" in outcome.ended and outcome.steps == 2


def test_a_model_in_a_loop_is_stopped(book):
    chat, outcome = talk(lambda chat: [("page_info", {"page": "2"})], book)
    assert outcome.steps == 5 and "5 steps" in outcome.ended


@pytest.mark.parametrize("ended, words", [
    (REFUSED, "declined"), (CUT_OFF, "cut off")])
def test_an_answer_that_is_no_use_ends_it(book, ended, words):
    """Not even its calls are carried out."""
    call = Call("a", "mark_blank", {"pages": "2", "why": "x"})
    _, outcome = talk([Reply(ended, "", [call], Tokens(output=10))], book)
    assert words in outcome.ended
    assert not books.read_book(book)["pages"][1]["is_blank"]


def test_the_limit_of_a_page_ends_the_page_and_that_of_the_run_the_run(book):
    def forever(chat):
        return [("page_info", {"page": "2"})]
    _, outcome = talk(forever, book, limit=0.05)
    assert "limit of $0.05" in outcome.ended
    with pytest.raises(OverLimit):
        talk(forever, book, of_run=spending(Limit("this run", 0.05)))


def test_a_lost_connection_is_counted_and_tried_again(book, monkeypatch):
    monkeypatch.setattr(conversation, "_WAITS", (0, 0))
    gone = ModelError("gone", maybe_billed=True)
    run = spending()
    _, outcome = talk([gone, "Fine."], book, of_run=run, limit=0.05)
    assert outcome.ended == conversation.FINISHED
    assert run.total > outcome.cost + 0.1       # not the fault of the page
    run = spending()
    with pytest.raises(ModelError):
        talk([gone, gone, gone], book, of_run=run)
    assert run.total == pytest.approx(3 * 0.3455, abs=0.001)
    run = spending()
    with pytest.raises(ModelError):
        talk([ModelError("no key")], book, of_run=run)
    assert run.total == 0


# ── What is to be done ────────────────────────────────────────────────────────

def test_a_page_in_review_is_open_until_it_is_raised(book):
    def points(position=2):
        return jobs.open_points(books.read_book(book), position)
    _put_in_review(book)
    assert points() == ["order unconfirmed"]
    commands.raise_issue(str(book), "2", "page", saw="x", recommends="y")
    assert points() == []
    issues.answer(book, 1, issues.AGENT, "crop it")
    assert points() == ["issue #1, which the user has left to you",
                        "order unconfirmed"]


def test_a_gap_is_settled_by_the_issue_on_the_page_before(book):
    _put_in_review(book, status="suspect", number=9)
    _put_in_review(book, "s2.png", status="suspect", number=10)
    assert jobs.pages_in_review(books.read_book(book)) == [2, 3]
    commands.raise_issue(str(book), "1", "missing scan", saw="x",
                         recommends="y")
    assert jobs.pages_in_review(books.read_book(book)) == []


def test_a_scan_made_twice_is_settled_by_the_issue_on_either(book):
    _put_in_review(book, status="suspect", number=8, duplicate_of=2)
    _put_in_review(book, "s2.png", status="suspect", number=8, duplicate_of=1)
    assert jobs.pages_in_review(books.read_book(book)) == [2, 3]
    commands.raise_issue(str(book), "3", "duplicate scan", saw="x",
                         recommends="y")
    assert jobs.pages_in_review(books.read_book(book)) == []


# ── A whole book ──────────────────────────────────────────────────────────────

LINES = ["The first line of the page", "tbe second line of it"]


@pytest.fixture
def read(book):
    """The book with its text read, so that nothing is to be processed."""
    cache = ImageCache(book / ".unshelve")
    for i in range(3):
        words = [{"text": word, "line": n, "bbox": [
            60 + 45 * k, 80 + 30 * n, 100 + 45 * k, 90 + 30 * n]}
            for n, line in enumerate(LINES)
            for k, word in enumerate(line.split())]
        cache.save_ocr(f"s{i}.png", {
            "full_text": " ".join(LINES), "words": words, "params": {},
            "blocks": [{"text": " ".join(LINES), "block_type": "paragraph"}]})
    commands.set_step(str(book), "ocr", enabled=True, why="text")
    return book


def _measure(model=OPUS, effort="medium", **kinds) -> None:
    from agent.book_run import price_mark
    costs.save("measured", {**costs.load("measured"), f"{model} {effort}": {
        "at": "2026-12-27T10:00:00", "fingerprint": jobs.fingerprint(),
        "prices": price_mark(costs.price_of(model)),
        "kinds": {kind: {"mean": cost, "p95": 2 * cost, "median": cost,
                         "pages": 9} for kind, cost in kinds.items()}}})


def _run(book, script, chats=None, model=OPUS, **options):
    said: list[str] = []
    result = run_book(str(book), model, say=said.append,
                      opener=opener(script, chats), **options)
    return result, "\n".join(said)


def test_a_run_settles_every_page_and_then_has_nothing_left(read):
    _put_in_review(read)

    def model(chat):
        if "is in Review" in chat.text and not chat.steps:
            return [("accept", {"page": "2", "why": "The text runs on"})]
        if "is to be looked over" in chat.text:
            return "Fine."
        if "tbe second" in chat.text and not chat.steps:
            return [("correct_text", {
                "page": chat.text.split("p.")[1][0], "wrong": "tbe",
                "right": "the", "why": "The print has an h"})]
        return "Done."
    chats: list[FakeChat] = []
    result, said = _run(read, model, chats, limit=5, proofread=True)
    assert result.paused is None
    assert {kind: len(costs) for kind, costs in result.by_kind.items()} \
        == {SETUP: 0, FLAGGED: 1, CLEAN: 2, TEXT: 3, BOOK: 0}
    project = books.read_book(read)
    assert project["pages"][1]["reviewed"] == ["order unconfirmed"]
    assert all(len(p["corrections"]) == 1 for p in project["pages"])
    assert {e["by"] for e in journal.entries(read)
            if e["did"].startswith("p.")} == {f"unshelve's agent ({OPUS})"}
    assert result.spent == pytest.approx(costs.spent_in_month())
    # The cache needs the same beginning for all pages of a kind
    for family in ("pages", "text"):
        same = {(c.instructions, str(c.tools)) for c in chats
                if c.instructions == jobs.FAMILIES[family].instructions()}
        assert len(same) == 1

    again, said = _run(read, model, limit=5, proofread=True)
    assert again.spent == 0 and "Nothing is left" in said


def test_what_the_agent_does_not_finish_becomes_an_issue(read):
    _put_in_review(read)
    result, said = _run(read, lambda chat: "Done.", limit=5)
    [issue] = issues.unsettled(books.read_book(read))
    assert issue["page"] == "s1.png" and "did not finish" in issue["saw"]
    assert result.paused is None and "raised as an issue" in said


def test_an_issue_left_to_the_agent_goes_back_to_the_user(read):
    commands.raise_issue(str(read), "2", "page", saw="Dark", recommends="?")
    issues.answer(read, 1, issues.AGENT, "make it lighter")
    _run(read, lambda chat: "Done.", limit=5)
    [issue] = issues.unsettled(books.read_book(read))
    assert issue["state"] == issues.OPEN and "left this to the agent" \
        in issue["saw"]


def test_a_run_pauses_at_its_limit_and_goes_on_later(read):
    result, said = _run(read, lambda chat: "Fine.", limit=0.08)
    assert "this run" in result.paused and result.spent <= 0.08
    looked = len(result.by_kind[CLEAN])
    assert 0 < looked < 3
    rest, _ = _run(read, lambda chat: "Fine.", limit=5)
    assert rest.paused is None and len(rest.by_kind[CLEAN]) == 3 - looked


def test_the_limit_of_the_month_counts_every_book(read):
    costs.save("settings", {"month_limit": 1.0})
    costs.log(cost=0.99, book="another")
    result, _ = _run(read, lambda chat: "Fine.", limit=5)
    assert "this month" in result.paused and result.spent == 0


def test_a_provider_that_fails_pauses_the_run(read):
    result, said = _run(read, lambda chat: ModelError("No connection."),
                        limit=5)
    assert result.paused == "No connection." and "Paused" in said


def test_a_book_that_is_in_use_pauses_the_run(read, monkeypatch):
    def busy(*args):
        raise lock.BookBusy("This book is in use by the web app.")
    monkeypatch.setattr(jobs, "look_over", busy)
    result, _ = _run(read, lambda chat: "Fine.", limit=5)
    assert "web app" in result.paused


def test_a_model_that_was_not_measured_needs_a_limit(read):
    with pytest.raises(CostError, match="not been measured"):
        _run(read, lambda chat: "Fine.")
    assert costs.logged() == []


def test_the_estimate_sets_the_limit(read):
    _measure(flagged=0.1, clean=0.04, text=0.1, book=0.2)
    result, said = _run(read, lambda chat: "Fine.")
    assert result.estimate == pytest.approx(0.12)
    assert "Limit for this run: $0.18" in said
    limits = page_limits(measured(OPUS, "medium"))
    assert limits[CLEAN] == pytest.approx(0.12)
    assert limits[BOOK] == pytest.approx(1.2)


def test_a_cheap_model_can_finish_a_page_that_is_full(read):
    _measure(flagged=0.1, clean=0.001, text=0.002, book=0.004)
    limits = page_limits(measured(OPUS, "medium"))
    assert limits[CLEAN] == limits[TEXT] == limits[BOOK] == 0.03
    assert limits[FLAGGED] == pytest.approx(0.3)


def test_the_few_pages_that_are_left_can_use_what_the_book_has_left(read):
    _measure(flagged=0.1, clean=0.04, text=0.1, book=0.2)
    assert spare_of(1.0, 0.9) == pytest.approx(0.6)
    assert spare_of(1.0, 2.0) == spare_of(None, 0.0) == 0
    _, said = _run(read, lambda chat: "Fine.", spare=0.6)
    assert "Limit for this run: $0.60" in said


def _again(pages: int) -> float:
    """What the second reading of doubtful lines is estimated to cost."""
    return second_reading.estimate(costs.price_of(OPUS), 0, pages)


def _accept(chat):
    """Accepts a page in Review, and finds nothing to do on the others."""
    if chat.steps == 0 and "is in Review" in chat.text:
        return [("accept", {"page": "2", "why": "It is fine."})]
    return "Fine."


def test_each_kind_of_work_can_have_its_own_model(read):
    _put_in_review(read)
    _measure(flagged=0.1, clean=0.04, text=0.05, book=0.2)
    _measure(SONNET, clean=0.02, text=0.03, book=0.1)
    _measure(SONNET, "high", text=0.04)
    chats: list[FakeChat] = []
    result, said = _run(
        read, _accept, chats, model=SONNET, proofread=True,
        models={FLAGGED: (OPUS, "medium"), TEXT: (SONNET, "high")})
    assert result.paused is None
    asked = {(c.model, c.effort, "is in Review" in c.text,
              "to be looked over" in c.text) for c in chats}
    assert asked == {(OPUS, "medium", True, False),
                     (SONNET, "medium", False, True),
                     (SONNET, "high", False, False)}
    # The estimate and the cost are those of all models together
    assert result.estimate == pytest.approx(
        0.1 + 2 * 0.02 + 3 * 0.04 + _again(3))
    assert f"({OPUS}, effort medium)" in said
    calls = costs.logged()
    assert {c["model"] for c in calls} == {OPUS, SONNET}
    assert result.spent == pytest.approx(sum(c["cost"] for c in calls))
    # The journal names the model that did it, not all of them
    assert {e["by"] for e in journal.entries(read)
            if e["did"].startswith("p.2: accepted")} \
        == {f"unshelve's agent ({OPUS})"}


def _chosen(model, models=None, effort="medium") -> dict:
    return {kind: (engine.price.model, engine.effort)
            for kind, engine in choose(model, effort, models).items()}


def test_without_a_model_the_pages_in_review_get_a_better_one():
    cheap = (DEFAULT_MODEL, "medium")
    assert _chosen(None) == {
        SETUP: (OPUS, "medium"), FLAGGED: (OPUS, "medium"), CLEAN: cheap,
        TEXT: cheap, BOOK: cheap}
    assert set(_chosen(None, effort="high").values()) \
        == {(OPUS, "high"), (DEFAULT_MODEL, "high")}
    # Naming some kinds of work leaves the others at the default
    assert _chosen(None, {TEXT: (SONNET, "high")}) == {
        SETUP: (OPUS, "medium"), FLAGGED: (OPUS, "medium"), CLEAN: cheap,
        TEXT: (SONNET, "high"), BOOK: cheap}
    assert _chosen(None, {FLAGGED: (SONNET, "medium")})[FLAGGED] \
        == (SONNET, "medium")


def test_a_model_that_is_named_does_all_the_work():
    assert set(_chosen(SONNET).values()) == {(SONNET, "medium")}
    assert set(_chosen(DEFAULT_MODEL).values()) == {(DEFAULT_MODEL, "medium")}


def test_a_run_uses_the_default_models(read):
    _put_in_review(read)
    _measure(flagged=0.1)
    _measure(DEFAULT_MODEL, clean=0.001, text=0.002)
    chats: list[FakeChat] = []
    result, _ = _run(read, _accept, chats, model=None, proofread=True)
    assert result.estimate == pytest.approx(
        0.1 + 2 * 0.001 + 3 * 0.002 + _again(3))
    assert {(c.model, "is in Review" in c.text) for c in chats} \
        == {(OPUS, True), (DEFAULT_MODEL, False)}


def test_the_limit_of_a_run_counts_all_its_models(read):
    _put_in_review(read)
    result, _ = _run(read, _accept, limit=0.12, proofread=True,
                     models={CLEAN: (SONNET, "medium"),
                             TEXT: (SONNET, "high")})
    assert "this run" in result.paused
    assert {c["model"] for c in costs.logged()} == {OPUS, SONNET}
    assert result.spent == pytest.approx(
        sum(c["cost"] for c in costs.logged()))
    assert result.spent <= 0.12


def test_only_the_models_that_are_needed_have_to_be_measured(read):
    _measure(flagged=0.1, clean=0.04)
    models = {TEXT: (SONNET, "high")}
    result, _ = _run(read, lambda chat: "Fine.", models=models)
    assert result.paused is None
    with pytest.raises(CostError, match=f"{SONNET} has not been measured "
                                        f"with effort high"):
        _run(read, lambda chat: "Fine.", models=models, proofread=True)


def test_an_estimate_needs_every_kind_of_work_measured():
    _measure(clean=0.04)
    result = measured(OPUS, "medium")
    assert estimate_cost(result, {CLEAN: [1, 2], TEXT: []}) \
        == pytest.approx(0.08)
    assert estimate_cost(result, {CLEAN: [1, 2], TEXT: [1]}) is None
    assert estimate_cost(None, {CLEAN: [1]}) is None


def test_a_page_is_looked_over_again_when_its_crop_has_changed(read):
    done, project = Done(str(read)), books.read_book(read)
    for page in project["pages"]:
        done.add(CLEAN, page["filename"], jobs.look_key(page))
    assert work_left(project, done, False, False)[CLEAN] == []
    box = project["pages"][0]["transforms"]["crop"]["params"]
    box["crop_box"] = [0, 0, 400, 500]
    assert work_left(project, Done(str(read)), False, False)[CLEAN] == [1]


def test_pages_the_user_is_asked_about_are_not_proofread_yet(read):
    commands.raise_issue(str(read), "2", "page", saw="x", recommends="y")
    work = work_left(books.read_book(read), Done(str(read)), True, False)
    assert work[TEXT] == [1, 3]


# ── The commands ──────────────────────────────────────────────────────────────

def test_the_command_line_has_them_and_the_mcp_server_has_not(read, capsys):
    import cli
    assert cli.main(["spending", "--limit", "20"]) == 0
    assert "Limit per month: $20.00" in capsys.readouterr().out
    assert costs.month_limit() == 20
    assert cli.main(["estimate", str(read), "--proofread"]) == 0
    assert "pages proofread: 3" in capsys.readouterr().out
    assert cli.main(["run", str(read)]) == 1
    assert "not been measured" in capsys.readouterr().err
    assert not set(own.OWN) & set(commands.TOOLS + commands.JOB_TOOLS)


def test_the_command_line_takes_a_model_for_each_kind_of_work(read, capsys):
    import cli
    _measure(clean=0.04, text=0.05)
    _measure(SONNET, "high", text=0.03)
    ask = ["estimate", str(read), "--proofread", "--model", OPUS, "--models"]
    assert cli.main([*ask, f"proofread={SONNET}:high"]) == 0
    said = capsys.readouterr().out
    assert f"3 x $0.0300 = $0.09  ({SONNET}, effort high)" in said
    assert f"3 x $0.0400 = $0.12  ({OPUS}, effort medium)" in said
    assert "Estimate: $0.22" in said
    assert cli.main([*ask, f"look-over={SONNET}"]) == 0
    assert f"{SONNET} with effort medium: run calibrate" \
        in capsys.readouterr().out
    for wrong, words in (("pages=x", "no kind of work pages"),
                         (f"review={SONNET}:most", "no effort 'most'"),
                         ("review=claude-unknown", "no price")):
        assert cli.main([*ask, wrong]) == 1
        assert words in capsys.readouterr().err


def test_spending_is_listed_by_book_and_kind():
    costs.log(cost=1.5, book="A", job="text", model=OPUS)
    costs.log(cost=0.25, book="B", job="clean", model=OPUS)
    text = own.spending()
    assert "$1.75 in 2 calls" in text and "A: $1.50" in text
    assert "$0.00 in 0 calls" in own.spending(month="2020-01")


# ── Claude ────────────────────────────────────────────────────────────────────

class Server:
    """Stands in for the Claude API and keeps the requests."""

    def __init__(self, *replies) -> None:
        self.replies, self.requests = list(replies), []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if request.url.path.endswith("count_tokens"):
            assert "max_tokens" not in body
            return httpx2.Response(200, json={"input_tokens": 1234})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx2.Response(reply, json={"type": "error", "error": {
                "type": "x", "message": "the reason"}})
        content, stop = reply
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": OPUS,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 20,
                      "cache_creation_input_tokens": 30,
                      "cache_read_input_tokens": 40}})


@pytest.fixture
def server(monkeypatch):
    def start(*replies):
        server = Server(*replies)
        client = anthropic.Anthropic(
            api_key="test", max_retries=0,
            http_client=anthropic.DefaultHttpxClient(
                transport=httpx2.MockTransport(server)))
        monkeypatch.setattr(claude, "_client", lambda: client)
        return server
    return start


@pytest.mark.parametrize("own, sent", [
    (" own-key ", "own-key"), ("", "shared-key")])
def test_unshelve_has_a_key_of_its_own(monkeypatch, own, sent):
    """It goes before a key that other programs use, and goes alone."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "shared-key")
    monkeypatch.setenv(claude.OWN_KEY, own)
    if own:
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "shared-token")
    seen = []

    def reply(request):
        seen.append(request.headers)
        return httpx2.Response(200, json={"input_tokens": 1})
    claude._client.cache_clear()
    client = claude._client().with_options(
        http_client=anthropic.DefaultHttpxClient(
            transport=httpx2.MockTransport(reply)))
    claude._client.cache_clear()
    client.messages.count_tokens(
        model=OPUS, messages=[{"role": "user", "content": "Hi"}])
    assert seen[0]["authorization"] == f"Bearer {sent}"
    assert "x-api-key" not in seen[0]


def _claude():
    picture = io.BytesIO()
    Image.new("RGB", (8, 8)).save(picture, "JPEG")
    return open_chat("claude", OPUS, "medium", "Be brief.",
                     [as_tool(commands.page_info)],
                     ["Look", picture.getvalue()])


THOUGHT = {"type": "thinking", "thinking": "", "signature": "sig"}
USE = {"type": "tool_use", "id": "t1", "name": "page_info",
       "input": {"page": "2"}}


def test_claude_gets_the_conversation_as_it_was(server):
    """The model's thinking goes back unchanged, and nothing that was sent
    before is changed, or the cache and the thinking are lost."""
    calls = server(([THOUGHT, USE], "tool_use"),
                   ([{"type": "text", "text": "Fine."}], "end_turn"))
    chat = _claude()
    reply = chat.send(9000)
    assert reply.ended == CALLS
    assert reply.calls == [Call("t1", "page_info", {"page": "2"})]
    assert reply.tokens == Tokens(10, 30, 40, 20)
    assert reply.tokens.input == 80
    chat.answer([Answer(reply.calls[0], ["No such page"], wrong=True)])
    last = chat.send(9000)
    assert (last.ended, last.text) == (DONE, "Fine.")

    first, second = calls.requests
    assert first["max_tokens"] == 9000
    assert first["output_config"] == {"effort": "medium"}
    assert "thinking" not in first and "tool_choice" not in first
    assert first["messages"][0]["content"][1]["source"]["media_type"] \
        == "image/jpeg"
    assert second["messages"][:1] == first["messages"]
    assert second["messages"][1]["content"] == [THOUGHT, USE]
    result = second["messages"][2]["content"][0]
    assert result["tool_use_id"] == "t1" and result["is_error"] is True
    assert {k: v for k, v in first.items() if k != "messages"} \
        == {k: v for k, v in second.items() if k != "messages"}


def test_claude_counts_the_tokens_of_the_next_request(server):
    calls = server()
    assert _claude().count() == 1234
    assert calls.requests[0]["tools"][0]["name"] == "page_info"


@pytest.mark.parametrize("stop, ended", [
    ("max_tokens", CUT_OFF), ("refusal", REFUSED), ("something new", CUT_OFF)])
def test_claude_says_how_a_reply_ended(server, stop, ended):
    server(([USE], stop))
    assert _claude().send(9000).ended == ended


@pytest.mark.parametrize("reply, words, billed", [
    (401, "UNSHELVE_ANTHROPIC_API_KEY", False), (404, "doesn't know", False),
    (429, "rate limit", False), (500, "500", False),
    (httpx2.ConnectError("x"), "can't be reached", True),
    (httpx2.ReadTimeout("x"), "can't be reached", True)])
def test_claude_errors_are_for_the_user(server, monkeypatch, reply, words,
                                        billed):
    monkeypatch.setattr(claude, "_WAITS", ())
    calls = server(reply)
    with pytest.raises(ModelError, match=words) as caught:
        _claude().send(9000)
    assert caught.value.maybe_billed is billed
    assert len(calls.requests) == 1


def test_claude_is_asked_again_when_it_is_busy(server, monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(claude.time, "sleep", waited.append)
    calls = server(529, 429, ([{"type": "text", "text": "Fine."}], "end_turn"))
    assert _claude().send(9000).text == "Fine."
    assert len(calls.requests) == 3 and waited == list(claude._WAITS[:2])


@pytest.mark.parametrize("lost_config", [False, True])
def test_without_a_sign_in_the_user_is_told_how_to_get_one(
        monkeypatch, tmp_path, lost_config):
    for name in (claude.OWN_KEY, "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                 "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    if lost_config:
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(claude, "_client",
                        lambda: anthropic.Anthropic(max_retries=0))
    with pytest.raises(ModelError, match="ant auth login"):
        _claude().count()
