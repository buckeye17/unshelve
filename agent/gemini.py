"""Gemini, through Google's SDK and its Interactions API.

- The conversation is kept here and sent whole each time (store=False), so
  that Google does not keep it for later turns.
- What the model sends goes back exactly as it came, with its thinking, or the
  API refuses the next request and nothing comes from the cache.
- Google's token counter takes neither instructions nor tools. count() goes by
  what the last reply says was counted, and guesses high for what is new.
"""
from __future__ import annotations

import base64
import json
import os
import time
from contextlib import contextmanager
from functools import lru_cache

from google import genai
from google.genai import types
# The SDK has no public name for the errors of the Interactions API
from google.genai._interactions import (APIConnectionError, APIError,
                                        APIStatusError)

from agent.chat import (CALLS, CUT_OFF, DONE, REFUSED, Answer, Call,
                        ModelError, Part, Reply, Tokens, Tool, asked_wait,
                        guess_tokens)

# A key for unshelve alone, as with the other providers
OWN_KEY = "UNSHELVE_GEMINI_API_KEY"

_NO_KEY = (f"There is no key for the Gemini API. Make one at aistudio.google."
           f"com/apikey, in a project with billing set up: without billing, "
           f"Google may use the pages to improve its products. Set {OWN_KEY} "
           f"to the key, and open a new terminal.")

# As in agent.claude: a busy API is asked again, a lost request is not. Google
# bills nothing for a request that it answers with an error.
_WAITS = (2, 8, 30, 60)
_LONGEST_WAIT = 120
_BUSY = {408, 429, 500, 502, 503, 504}
_TIMEOUT = 600_000      # milliseconds

# The finest there is. The next one has half the tokens for a picture, few for
# a page of small print.
_RESOLUTION = "ultra_high"
_PICTURE_TOKENS = 2400      # about 2,240, says Google

_ENDED = {"completed": DONE, "requires_action": CALLS}

# Why the API holds back an answer. "recitation" is text that it takes for a
# copy of a published work, which a page of a book is.
_BLOCKED = {"safety", "recitation", "language", "prohibited_content", "spii",
            "blocklist", "content_blocked"}


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    key = os.environ.get(OWN_KEY, "").strip()
    if not key:
        raise ModelError(_NO_KEY)
    return genai.Client(api_key=key, enterprise=False,
                        http_options=_options())


def _options(**more) -> types.HttpOptions:
    # The SDK would ask again by itself, also after a lost connection, and
    # not say what that may have cost
    return types.HttpOptions(timeout=_TIMEOUT, **more,
                             retry_options=types.HttpRetryOptions(attempts=1))


class GeminiChat:
    def __init__(self, model: str, effort: str, instructions: str,
                 tools: list[Tool], parts: list[Part]) -> None:
        self._effort = effort
        self._request = {"model": model, "store": False,
                         "system_instruction": instructions}
        if tools:
            self._request["tools"] = [{
                "type": "function", "name": tool.name,
                "description": tool.description, "parameters": tool.schema}
                for tool in tools]
        self._steps: list[dict] = []
        # The tokens of the conversation up to the last reply, and a guess
        # for what was added since
        self._known = 0
        self._new = _guess([instructions, json.dumps(
            self._request.get("tools", []))])
        self._add(parts)

    def count(self) -> int:
        _client()       # is there a key?
        return self._known + self._new

    def send(self, most_output: int) -> Reply:
        try:
            with _errors():
                answer = self._create(most_output)
        except _Blocked:
            return Reply(REFUSED, "", [], Tokens())
        steps = answer.steps or []
        self._steps += [step.model_dump() for step in steps]
        tokens = _tokens(answer.usage) or Tokens(written=self.count())
        self._known, self._new = tokens.input + tokens.output, 0
        calls = [Call(step.id, step.name, step.arguments) for step in steps
                 if step.type == "function_call"]
        text = "\n".join(
            part.text for step in steps if step.type == "model_output"
            for part in step.content or [] if part.type == "text")
        ended = _ENDED.get(answer.status, CUT_OFF)
        if ended in (DONE, CALLS):
            ended = CALLS if calls else DONE
        elif any(error.code in _BLOCKED for error in answer.errors or []):
            ended = REFUSED
        return Reply(ended, text, calls, tokens)

    def _create(self, most_output: int):
        for wait in (*_WAITS, None):
            try:
                return _client().interactions.create(
                    input=self._steps, automatic_continuation=False,
                    generation_config={"thinking_level": self._effort,
                                       "max_output_tokens": most_output},
                    **self._request)
            except APIStatusError as exc:
                # A used-up quota of the day does not come back in a minute
                if wait is None or exc.status_code not in _BUSY \
                        or _reason(exc)[0] == "quota_exceeded":
                    raise
                time.sleep(min(asked_wait(exc) or wait, _LONGEST_WAIT))

    def answer(self, answers: list[Answer]) -> None:
        for answer in answers:
            self._steps.append({
                "type": "function_result", "name": answer.call.name,
                "call_id": answer.call.id, "is_error": answer.wrong,
                "result": _content(answer.parts)})
            self._new += _guess(answer.parts)

    def say(self, text: str) -> None:
        self._add([text])

    def _add(self, parts: list[Part]) -> None:
        self._steps.append({"type": "user_input", "content": _content(parts)})
        self._new += _guess(parts)


def _guess(parts: list[Part]) -> int:
    return guess_tokens(parts, _PICTURE_TOKENS)


def _content(parts: list[Part]) -> list[dict]:
    return [{"type": "text", "text": part} if isinstance(part, str) else
            {"type": "image", "mime_type": "image/jpeg",
             "resolution": _RESOLUTION,
             "data": base64.standard_b64encode(part).decode()}
            for part in parts]


def _tokens(usage) -> Tokens | None:
    """None if the reply does not say. What did not come from the cache counts
    as put into it: the API does not say how much was, and from 2027-01-12
    Gemini 4 charges more for that. The end of a request never is, so this is
    slightly too high from then on."""
    if usage is None or not usage.total_input_tokens:
        return None
    cached = min(usage.total_cached_tokens or 0, usage.total_input_tokens)
    # The thinking is billed as output, and counted apart
    output = max((usage.total_output_tokens or 0)
                 + (usage.total_thought_tokens or 0),
                 (usage.total_tokens or 0) - usage.total_input_tokens)
    return Tokens(written=usage.total_input_tokens - cached, read=cached,
                  output=output)


class _Blocked(Exception):
    pass


def _reason(exc: APIStatusError) -> tuple[str, str]:
    """The API's code for an error, and its words."""
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    if not isinstance(error, dict):
        return "", exc.message
    return str(error.get("code", "")), str(error.get("message", exc.message))


@contextmanager
def _errors():
    try:
        yield
    except APIStatusError as exc:
        (code, words), status = _reason(exc), exc.status_code
        if code in _BLOCKED:
            raise _Blocked from exc
        if status in (401, 403):
            raise ModelError(f"The Gemini API does not accept the key in "
                             f"{OWN_KEY}, or its project may not use this "
                             f"model. It says: {words}") from exc
        if status == 404:
            raise ModelError(f"The Gemini API doesn't have this model: "
                             f"{words}") from exc
        if status == 429:
            raise ModelError(f"The rate limit of the Gemini API is reached. "
                             f"Go on later. It says: {words}") from exc
        why = "has no credit left for" if status == 402 else "refused"
        raise ModelError(f"The Gemini API {why} a request ({status}): "
                         f"{words}") from exc
    except APIConnectionError as exc:       # or timed out
        raise ModelError("The Gemini API can't be reached. Check the internet "
                         "connection.", maybe_billed=True) from exc
    except APIError as exc:
        raise ModelError(f"The Gemini API sent an answer that can't be read: "
                         f"{exc.message[:200]}", maybe_billed=True) from exc
