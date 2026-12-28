"""The adapter for hosts of open-weight models (agent.openai_style). A server
that follows a script answers: nothing here is sent to a host."""
from __future__ import annotations

import json

import httpx2
import openai
import pytest

from agent import commands, costs, openai_style
from agent.calibrate import _SmokeBox, _number_picture
from agent.chat import (CALLS, CUT_OFF, DONE, REFUSED, Answer, Call,
                        ModelError, Tokens, open_chat)
from agent.conversation import FINISHED, converse
from agent.costs import Limit, Spending
from agent.toolbox import Toolbox, as_tool

MODEL = "accounts/fireworks/models/glm-5p3-flash"
USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSHELVE_HOME", str(tmp_path / "home"))


class Server:
    """Its replies are (message, finish_reason[, usage[, headers]]), the
    number of an error, or an exception."""

    def __init__(self, *replies) -> None:
        self.replies, self.requests = list(replies), []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx2.Response(reply, json={"error": {
                "message": "the reason"}})
        message, ended, usage, headers = (*reply, USAGE, {})[:4] \
            if len(reply) < 4 else reply
        return httpx2.Response(200, headers=headers, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": ended,
                         "message": {"role": "assistant", **message}}],
            "usage": usage})


@pytest.fixture
def server(monkeypatch):
    def start(*replies):
        server = Server(*replies)
        client = openai.OpenAI(
            api_key="test", base_url="https://host.test/v1", max_retries=0,
            http_client=openai.DefaultHttpxClient(
                transport=httpx2.MockTransport(server)))
        monkeypatch.setattr(openai_style, "_client", lambda host: client)
        return server
    return start


def chat(provider="fireworks", tools=(commands.page_info,)):
    return open_chat(provider, MODEL, "medium", "Be brief.",
                     [as_tool(tool) for tool in tools], ["Look", b"jpeg"])


def use(id="t1", name="page_info", arguments='{"page": "2"}'):
    return {"id": id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


SAID = ({"content": "Fine."}, "stop")


def test_a_conversation_only_grows(server):
    calls = server(({"content": None, "tool_calls": [use()]}, "tool_calls"),
                   SAID)
    talk = chat()
    reply = talk.send(9000)
    assert reply.ended == CALLS
    assert reply.calls == [Call("t1", "page_info", {"page": "2"})]
    talk.answer([Answer(reply.calls[0], ["No such page"], wrong=True)])
    last = talk.send(8000)
    assert (last.ended, last.text) == (DONE, "Fine.")

    first, second = calls.requests
    assert first["max_tokens"] == 9000
    assert first["reasoning_effort"] == "medium"
    assert first["tools"][0]["function"]["name"] == "page_info"
    assert first["messages"][0] == {"role": "system", "content": "Be brief."}
    assert first["messages"][1]["content"][1]["image_url"]["url"] \
        == "data:image/jpeg;base64,anBlZw=="
    assert second["messages"][:2] == first["messages"]
    assert second["messages"][2]["tool_calls"][0]["id"] == "t1"
    assert second["messages"][3] == {
        "role": "tool", "tool_call_id": "t1", "content": "Error: No such page"}
    assert first["prompt_cache_key"] == second["prompt_cache_key"]


def test_pictures_come_after_the_answers_of_all_tools(server):
    """A tool can only answer in text there, and nothing may stand between
    the answers to the calls of one reply."""
    calls = server(({"tool_calls": [use("a"), use("b")]}, "tool_calls"), SAID)
    talk = chat()
    one, other = talk.send(9000).calls
    talk.answer([Answer(one, ["Page 2", b"jpeg"]), Answer(other, ["Text"])])
    talk.send(9000)
    *_, a, b, shown = calls.requests[1]["messages"]
    assert [a["tool_call_id"], b["tool_call_id"]] == ["a", "b"]
    assert "next message" in a["content"] and b["content"] == "Text"
    assert shown["role"] == "user"
    assert [part["type"] for part in shown["content"]] == ["text", "image_url"]
    assert "page_info" in shown["content"][0]["text"]


@pytest.mark.parametrize("name", ["reasoning_content", "reasoning"])
def test_the_thinking_goes_back_under_its_own_name(server, name):
    calls = server(({"tool_calls": [use()], name: "Hm."}, "tool_calls"), SAID)
    talk = chat()
    talk.answer([Answer(talk.send(9000).calls[0], ["Fine"])])
    talk.send(9000)
    assert calls.requests[1]["messages"][2][name] == "Hm."


@pytest.mark.parametrize("message, reason, ended", [
    ({"content": "Yes"}, "eos", DONE),
    ({"tool_calls": [use()]}, "stop", CALLS),
    ({"tool_calls": [use()]}, "length", CUT_OFF),
    ({"content": ""}, "content_filter", REFUSED),
    ({"content": "Yes"}, "something new", CUT_OFF)])
def test_how_a_reply_ended(server, message, reason, ended):
    server((message, reason))
    assert chat().send(9000).ended == ended


@pytest.mark.parametrize("written", ['{"page": ', '["2"]'])
def test_the_model_is_told_of_arguments_that_are_not_json(
        server, tmp_path, written):
    calls = server(({"tool_calls": [use(arguments=written)]}, "tool_calls"),
                   SAID)
    talk = chat()
    [call] = talk.send(9000).calls
    answer = Toolbox(str(tmp_path), [commands.page_info]).use(call)
    assert answer.wrong and "not a JSON object" in answer.parts[0]
    talk.answer([answer])
    talk.send(9000)
    back = calls.requests[1]["messages"][2]["tool_calls"][0]["function"]
    json.loads(back["arguments"])       # or the host refuses the request


@pytest.mark.parametrize("usage, headers, tokens", [
    (USAGE, {}, Tokens(fresh=100, output=20)),
    ({**USAGE, "prompt_tokens_details": {"cached_tokens": 60}}, {},
     Tokens(fresh=40, read=60, output=20)),
    ({**USAGE, "cached_tokens": 60}, {}, Tokens(fresh=40, read=60, output=20)),
    (USAGE, {"fireworks-cached-prompt-tokens": "60"},
     Tokens(fresh=40, read=60, output=20)),
    ({**USAGE, "total_tokens": 150}, {}, Tokens(fresh=100, output=50)),
    (None, {}, Tokens())])
def test_tokens_as_they_are_billed(server, usage, headers, tokens):
    server(({"content": "Fine."}, "stop", usage, headers))
    assert chat().send(9000).tokens == tokens


def test_the_count_goes_by_what_the_host_counted(server):
    server(({"tool_calls": [use()]}, "tool_calls"))
    talk = chat()
    assert talk.count() > openai_style._PICTURE_TOKENS
    [call] = talk.send(9000).calls
    assert talk.count() == 120
    talk.answer([Answer(call, ["x" * 300])])
    assert 220 <= talk.count() <= 240


@pytest.mark.parametrize("reply, words, billed", [
    (401, "UNSHELVE_FIREWORKS_API_KEY", False), (402, "no credit", False),
    (404, "doesn't have", False), (400, "refused", False),
    (429, "rate limit", False), (503, "503", False), (504, "504", True),
    (httpx2.ConnectError("x"), "can't be reached", True),
    (httpx2.ReadTimeout("x"), "can't be reached", True)])
def test_errors_are_for_the_user(server, monkeypatch, reply, words, billed):
    monkeypatch.setattr(openai_style, "_WAITS", ())
    server(reply)
    with pytest.raises(ModelError, match=words) as caught:
        chat().send(9000)
    assert caught.value.maybe_billed is billed


def test_a_busy_host_is_asked_again_but_a_lost_request_is_not(
        server, monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(openai_style.time, "sleep", waited.append)
    calls = server(429, 503, SAID)
    assert chat().send(9000).text == "Fine."
    assert waited == list(openai_style._WAITS[:2])
    calls = server(504)
    with pytest.raises(ModelError):
        chat().send(9000)
    assert len(calls.requests) == 1


@pytest.mark.parametrize("provider", ["fireworks", "together"])
def test_without_a_key_the_user_is_told_where_to_get_one(
        monkeypatch, provider):
    host = openai_style.HOSTS[provider]
    monkeypatch.setenv(host.key, " ")
    with pytest.raises(ModelError, match=host.key):
        chat(provider).count()


def test_every_model_in_the_price_table_has_an_adapter(monkeypatch):
    for name in costs.models():
        price = costs.price_of(name)
        assert {"input", "written", "read", "output"} <= set(price.rates)
        open_chat(price.provider, name, "medium", "", [], ["Test"])


def test_the_smoke_test_goes_through(server):
    box = _SmokeBox()
    server(({"tool_calls": [use(name="report", arguments=json.dumps(
        {"number": box.number}))]}, "tool_calls"), SAID)
    talk = open_chat("fireworks", MODEL, "medium", "Use the tool.",
                     box.tools(), ["Report", _number_picture(box.number)])
    spending = Spending(costs.price_of(MODEL), "medium",
                        [Limit("the test", 1.0)])
    outcome = converse(talk, box, spending, {"book": "B", "job": "smoke"},
                       Limit("this job", 1.0), 4)
    assert outcome.ended == FINISHED and box.told == box.number
    assert spending.total == pytest.approx(2 * (100 * .15 + 20 * .5) / 1e6)
