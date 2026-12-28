"""Open-weight models, on American hosts with an OpenAI-style API.

They differ from Claude in what this adapter has to make up for:

- What a tool gave back can only be text. Its pictures follow in a message of
  the user's.
- No host counts tokens in advance. count() goes by what the host counted for
  the last request, and guesses high for what is new, so that limits hold.
- The names of some fields differ from host to host and model to model: the
  model's thinking, and what came from the cache.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from functools import lru_cache
from typing import NamedTuple

import openai

from agent.chat import (CALLS, CUT_OFF, DONE, REFUSED, Answer, Call,
                        ModelError, Part, Reply, Tokens, Tool)


class Host(NamedTuple):
    name: str
    url: str
    key: str        # the environment variable, for unshelve alone
    keys_at: str    # where the user gets one


HOSTS = {
    "fireworks": Host("Fireworks AI", "https://api.fireworks.ai/inference/v1",
                      "UNSHELVE_FIREWORKS_API_KEY", "app.fireworks.ai"),
    "together": Host("Together AI", "https://api.together.ai/v1",
                     "UNSHELVE_TOGETHER_API_KEY", "api.together.ai"),
}

# As in agent.claude: a busy host is asked again, a lost request is not
_WAITS = (2, 8, 30, 60)
_LONGEST_WAIT = 120
# The host gave up on a request it had begun, which may have cost money
_GAVE_UP = {408, 504, 524}

# Guesses on the high side. A picture: the most that Together counts for one.
# English has about four letters to a token, other scripts fewer.
_PICTURE_TOKENS = 6404
_BYTES_PER_TOKEN = 3

_ENDED = {"stop": DONE, "eos": DONE, "tool_calls": CALLS,
          "function_call": CALLS, "content_filter": REFUSED}
_THINKING = ("reasoning_content", "reasoning")


@lru_cache(maxsize=None)
def _client(host: Host) -> openai.OpenAI:
    key = os.environ.get(host.key, "").strip()
    if not key:
        raise ModelError(f"There is no key for {host.name}. Make one at "
                         f"{host.keys_at}, set {host.key} to it, and open a "
                         f"new terminal.")
    return openai.OpenAI(api_key=key, base_url=host.url, max_retries=0)


class OpenAIStyleChat:
    def __init__(self, provider: str, model: str, effort: str,
                 instructions: str, tools: list[Tool],
                 parts: list[Part]) -> None:
        self._host = HOSTS[provider]
        self._request = {"model": model, "reasoning_effort": effort}
        if tools:
            self._request["tools"] = [{"type": "function", "function": {
                "name": tool.name, "description": tool.description,
                "parameters": tool.schema}} for tool in tools]
        # Requests with the same beginning go to the same cache
        self._request["extra_body"] = {"prompt_cache_key": hashlib.sha256(
            instructions.encode()).hexdigest()[:16]}
        self._messages: list[dict] = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": _content(parts)}]
        # The tokens of the conversation up to the last reply, and a guess
        # for what was added since
        self._known = 0
        self._new = _guess([instructions, json.dumps(
            self._request.get("tools", [])), *parts])

    def count(self) -> int:
        _client(self._host)     # is there a key?
        return self._known + self._new

    def send(self, most_output: int) -> Reply:
        with _errors(self._host):
            raw = self._create(most_output)
            answer = raw.parse()
        if not answer.choices:
            raise ModelError(f"{self._host.name} sent an empty answer.",
                             maybe_billed=True)
        choice, tokens = answer.choices[0], _tokens(answer.usage, raw.headers)
        message = choice.message
        calls = [_call(call, f"call_{len(self._messages)}_{i}")
                 for i, call in enumerate(message.tool_calls or [])
                 if call.type == "function"]
        self._messages.append(_as_sent_back(message, calls))
        if tokens.input:
            self._known, self._new = tokens.input + tokens.output, 0
        ended = _ENDED.get(choice.finish_reason, CUT_OFF)
        if ended in (DONE, CALLS):      # some hosts say "stop" for both
            ended = CALLS if calls else DONE
        return Reply(ended, message.content or "", calls, tokens)

    def _create(self, most_output: int):
        create = _client(self._host).chat.completions.with_raw_response.create
        for wait in (*_WAITS, None):
            try:
                return create(messages=self._messages, max_tokens=most_output,
                              **self._request)
            except (openai.RateLimitError, openai.InternalServerError) as exc:
                if wait is None or exc.status_code in _GAVE_UP:
                    raise
                time.sleep(min(_asked_wait(exc) or wait, _LONGEST_WAIT))

    def answer(self, answers: list[Answer]) -> None:
        pictures: list[Part] = []
        for answer in answers:
            text = "\n".join(p for p in answer.parts if isinstance(p, str))
            if answer.wrong:
                text = f"Error: {text}"
            if shown := [p for p in answer.parts if isinstance(p, bytes)]:
                text += "\nThe picture is in the next message."
                pictures += [f"The picture from {answer.call.name} "
                             f"{json.dumps(answer.call.arguments)}:", *shown]
            self._messages.append({"role": "tool", "content": text,
                                   "tool_call_id": answer.call.id})
            self._new += _guess([text])
        if pictures:
            self._add(pictures)

    def say(self, text: str) -> None:
        self._add([text])

    def _add(self, parts: list[Part]) -> None:
        self._messages.append({"role": "user", "content": _content(parts)})
        self._new += _guess(parts)


def _guess(parts: list[Part]) -> int:
    return sum(_PICTURE_TOKENS if isinstance(part, bytes) else
               math.ceil(len(part.encode()) / _BYTES_PER_TOKEN) + 10
               for part in parts)


def _content(parts: list[Part]) -> list[dict]:
    return [{"type": "text", "text": part} if isinstance(part, str) else
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64,"
                       + base64.standard_b64encode(part).decode()}}
            for part in parts]


def _call(call, spare_id: str) -> Call:
    """Arguments that are not as they should be go on under a name that no
    tool has, so that the model is told and can call again."""
    written = call.function.arguments or "{}"
    try:
        arguments = json.loads(written)
    except ValueError:
        arguments = None
    if not isinstance(arguments, dict):
        arguments = {"not a JSON object": written}
    return Call(call.id or spare_id, call.function.name, arguments)


def _as_sent_back(message, calls: list[Call]) -> dict:
    """The model's reply as the next request has it, with its thinking under
    the name it came with."""
    back = {"role": "assistant", "content": message.content or ""}
    if calls:
        back["tool_calls"] = [{"id": call.id, "type": "function", "function": {
            "name": call.name, "arguments": json.dumps(call.arguments)}}
            for call in calls]
    for name in _THINKING:
        if thought := getattr(message, name, None):
            back[name] = thought
            break
    return back


def _tokens(usage, headers) -> Tokens:
    """No host charges for putting input into the cache. Where one does not
    say what came from it, all input counts at the full price."""
    if usage is None:
        return Tokens()
    details = usage.prompt_tokens_details
    cached = (details and details.cached_tokens) \
        or getattr(usage, "cached_tokens", None) \
        or int(headers.get("fireworks-cached-prompt-tokens") or 0)
    cached = min(cached, usage.prompt_tokens)
    # The thinking is billed as output, whether or not it is in the count
    output = max(usage.completion_tokens or 0,
                 (usage.total_tokens or 0) - usage.prompt_tokens)
    return Tokens(fresh=usage.prompt_tokens - cached, read=cached,
                  output=output)


def _asked_wait(exc: openai.APIStatusError) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after", ""))
    except ValueError:
        return None


@contextmanager
def _errors(host: Host):
    try:
        yield
    except openai.AuthenticationError as exc:
        raise ModelError(f"{host.name} does not accept the key in {host.key}. "
                         f"It says: {exc.message}") from exc
    except openai.NotFoundError as exc:
        raise ModelError(f"{host.name} doesn't have this model: "
                         f"{exc.message}") from exc
    except openai.RateLimitError as exc:
        raise ModelError(f"The rate limit of {host.name} is reached. Go on "
                         f"later. It says: {exc.message}") from exc
    except openai.APIStatusError as exc:
        why = "has no credit left for" if exc.status_code == 402 else "refused"
        raise ModelError(f"{host.name} {why} a request ({exc.status_code}): "
                         f"{exc.message}",
                         maybe_billed=exc.status_code in _GAVE_UP) from exc
    except openai.APIConnectionError as exc:        # or timed out
        raise ModelError(f"{host.name} can't be reached. Check the internet "
                         f"connection.", maybe_billed=True) from exc
