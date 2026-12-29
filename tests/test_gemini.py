"""The adapter for Gemini (agent.gemini). A server that follows a script
answers: nothing here is sent to Google."""
from __future__ import annotations

import json

import httpx2
import pytest
from google import genai

from agent import commands, costs, gemini
from agent.calibrate import _SmokeBox, _number_picture
from agent.chat import (CALLS, CUT_OFF, DONE, REFUSED, Answer, Call,
                        ModelError, Tokens, open_chat)
from agent.conversation import FINISHED, converse
from agent.costs import Limit, Spending
from agent.toolbox import as_tool

MODEL = "gemini-helium"
USAGE = {"total_input_tokens": 100, "total_output_tokens": 5,
         "total_thought_tokens": 15, "total_tokens": 120}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSHELVE_HOME", str(tmp_path / "home"))


class Server:
    """Its replies are (steps, status[, more fields]), (number, code) for an
    error, a text that is no answer, or an exception."""

    def __init__(self, *replies) -> None:
        self.replies, self.requests = list(replies), []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return httpx2.Response(200, text=reply)
        if isinstance(reply[0], int):
            return httpx2.Response(reply[0], json={"error": {
                "code": reply[1], "message": "the reason"}})
        steps, status, more = (*reply, {})[:3]
        return httpx2.Response(200, json={
            "id": "i", "status": status, "steps": steps, "usage": USAGE,
            **more})


@pytest.fixture
def server(monkeypatch):
    def start(*replies):
        server = Server(*replies)
        client = genai.Client(
            api_key="test", enterprise=False, http_options=gemini._options(
                httpx_client=httpx2.Client(
                    transport=httpx2.MockTransport(server))))
        monkeypatch.setattr(gemini, "_client", lambda: client)
        return server
    return start


def chat():
    return open_chat("gemini", MODEL, "medium", "Be brief.",
                     [as_tool(commands.page_info)], ["Look", b"jpeg"])


def use(id="t1", name="page_info", **arguments):
    return {"type": "function_call", "id": id, "name": name,
            "arguments": arguments or {"page": "2"}}


def words(*texts):
    return {"type": "model_output",
            "content": [{"type": "text", "text": text} for text in texts]}


THOUGHT = {"type": "thought", "signature": "c2lnAP8=", "summary": []}
SAID = ([words("Fine.")], "completed")


def test_a_conversation_only_grows(server):
    steps = [THOUGHT, {**use(), "a field of next year": 1}]
    calls = server((steps, "requires_action"), SAID)
    talk = chat()
    reply = talk.send(9000)
    assert reply.ended == CALLS
    assert reply.calls == [Call("t1", "page_info", {"page": "2"})]
    talk.answer([Answer(reply.calls[0], ["No such page"], wrong=True)])
    last = talk.send(8000)
    assert (last.ended, last.text) == (DONE, "Fine.")

    first, second = calls.requests
    assert first["store"] is False and second["store"] is False
    assert first["generation_config"] == {"thinking_level": "medium",
                                          "max_output_tokens": 9000}
    assert first["system_instruction"] == "Be brief."
    assert first["tools"][0]["name"] == "page_info"
    [asked] = first["input"]
    assert asked["content"][1] == {
        "type": "image", "mime_type": "image/jpeg", "data": "anBlZw==",
        "resolution": "ultra_high"}
    # What the model sent goes back as it came, or the API refuses it
    assert second["input"][:3] == [asked, *steps]
    assert second["input"][3] == {
        "type": "function_result", "call_id": "t1", "name": "page_info",
        "is_error": True, "result": [{"type": "text",
                                      "text": "No such page"}]}
    assert second["tools"] == first["tools"]


def test_a_tool_answers_with_its_picture(server):
    calls = server(([use("a"), use("b")], "requires_action"), SAID)
    talk = chat()
    one, other = talk.send(9000).calls
    talk.answer([Answer(one, ["Page 2", b"jpeg"]), Answer(other, ["Text"])])
    talk.send(9000)
    *_, a, b = calls.requests[1]["input"]
    assert [a["call_id"], b["call_id"]] == ["a", "b"]
    assert [part["type"] for part in a["result"]] == ["text", "image"]


@pytest.mark.parametrize("steps, status, more, ended", [
    ([words("Yes")], "completed", {}, DONE),
    ([use()], "completed", {}, CALLS),
    ([words("I am")], "incomplete", {}, CUT_OFF),
    ([use()], "incomplete", {}, CUT_OFF),
    ([], "failed", {"errors": [{"code": "recitation"}]}, REFUSED),
    ([], "failed", {"errors": [{"code": "malformed_function_call"}]}, CUT_OFF),
    (None, "something new", {}, CUT_OFF)])
def test_how_a_reply_ended(server, steps, status, more, ended):
    server((steps, status, more))
    assert chat().send(9000).ended == ended


def test_a_blocked_page_is_the_models_refusal_not_an_error(server):
    server((400, "recitation"))
    reply = chat().send(9000)
    assert (reply.ended, reply.tokens) == (REFUSED, Tokens())


def test_only_the_text_is_the_answer(server):
    server(([THOUGHT, words("One", "two"), {"type": "new"}, words("three")],
            "completed"))
    assert chat().send(9000).text == "One\ntwo\nthree"


@pytest.mark.parametrize("usage, tokens", [
    (USAGE, Tokens(written=100, output=20)),
    ({**USAGE, "total_cached_tokens": 60},
     Tokens(written=40, read=60, output=20)),
    ({**USAGE, "total_tokens": 150}, Tokens(written=100, output=50)),
    ({"total_input_tokens": 100, "total_output_tokens": 5},
     Tokens(written=100, output=5))])
def test_tokens_as_they_are_billed(server, usage, tokens):
    server((*SAID, {"usage": usage}))
    assert chat().send(9000).tokens == tokens


def test_a_reply_without_a_count_is_not_free(server):
    server((*SAID, {"usage": None}))
    talk = chat()
    guess = talk.count()
    assert talk.send(9000).tokens == Tokens(written=guess)


def test_the_count_goes_by_what_google_counted(server):
    server(([use()], "requires_action"))
    talk = chat()
    assert talk.count() > gemini._PICTURE_TOKENS
    [call] = talk.send(9000).calls
    assert talk.count() == 120
    talk.answer([Answer(call, ["x" * 300, b"jpeg"])])
    assert talk.count() == 120 + 110 + gemini._PICTURE_TOKENS


@pytest.mark.parametrize("reply, text, billed", [
    ((401, "authentication"), gemini.OWN_KEY, False),
    ((403, "permission_denied"), gemini.OWN_KEY, False),
    ((402, "payment_required"), "no credit", False),
    ((404, "model_not_found"), "doesn't have", False),
    ((400, "invalid_request"), "refused.*the reason", False),
    ((429, "rate_limit_exceeded"), "rate limit", False),
    ((503, "service_unavailable"), "503", False),
    ((504, "deadline_exceeded"), "504", False),
    ("nonsense", "can't be read", True),
    (httpx2.ConnectError("x"), "can't be reached", True),
    (httpx2.ReadTimeout("x"), "can't be reached", True)])
def test_errors_are_for_the_user(server, monkeypatch, reply, text, billed):
    monkeypatch.setattr(gemini, "_WAITS", ())
    calls = server(reply)
    with pytest.raises(ModelError, match=text) as caught:
        chat().send(9000)
    assert caught.value.maybe_billed is billed
    assert len(calls.requests) == 1     # the SDK did not ask again by itself


def test_a_busy_api_is_asked_again_but_not_in_vain(server, monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(gemini.time, "sleep", waited.append)
    calls = server((429, "rate_limit_exceeded"), (504, "x"), SAID)
    assert chat().send(9000).text == "Fine."
    assert waited == list(gemini._WAITS[:2])
    assert calls.requests[0] == calls.requests[2]
    for once in ((429, "quota_exceeded"), httpx2.ReadTimeout("x")):
        calls = server(once)
        with pytest.raises(ModelError):
            chat().send(9000)
        assert len(calls.requests) == 1


def test_only_its_own_key_is_used(monkeypatch):
    """Not one that other programs share, nor Google's business cloud, which
    the SDK would pick from the environment."""
    monkeypatch.setenv("GEMINI_API_KEY", "shared")
    monkeypatch.setenv("GOOGLE_API_KEY", "shared")
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    monkeypatch.setenv(gemini.OWN_KEY, " ")
    gemini._client.cache_clear()
    with pytest.raises(ModelError, match=gemini.OWN_KEY):
        chat().count()
    monkeypatch.setenv(gemini.OWN_KEY, "own")
    client = gemini._client()
    gemini._client.cache_clear()
    assert client._api_client.api_key == "own"
    assert not client.vertexai


def test_a_price_changes_on_the_day_that_is_announced(monkeypatch):
    for day, written in (("2027-01-11", 1.5), ("2027-01-12", 1.875),
                         ("2028-01-01", 1.875)):
        monkeypatch.setattr(costs, "_now", lambda: f"{day}T09:00:00+01:00")
        price = costs.price_of(MODEL)
        assert price.cost(Tokens(written=1_000_000)) == written
        assert set(price.rates) == {"input", "written", "read", "output"}


def test_the_smoke_test_goes_through(server):
    box = _SmokeBox()
    server(([THOUGHT, use(name="report", number=box.number)],
            "requires_action"), SAID)
    talk = open_chat("gemini", MODEL, "medium", "Use the tool.", box.tools(),
                     ["Report", _number_picture(box.number)])
    price = costs.price_of(MODEL)
    spending = Spending(price, "medium", [Limit("the test", 1.0)])
    outcome = converse(talk, box, spending, {"book": "B", "job": "smoke"},
                       Limit("this job", 1.0), 4)
    assert outcome.ended == FINISHED and box.told == box.number
    assert spending.total == pytest.approx(
        2 * price.cost(Tokens(written=100, output=20)))
