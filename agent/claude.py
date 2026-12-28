"""Claude, through Anthropic's SDK.

The instructions and tools are the same for every page of a job, and a
conversation only grows, so both are cached: a step pays the full price only
for what is new in it.

A refused request isn't passed on to another model (the API's "fallbacks").
The limits and measured costs are those of one model, and a page that a model
won't work on goes to the user.
"""
from __future__ import annotations

import base64
import os
import time
from contextlib import contextmanager
from functools import lru_cache

import anthropic

from agent.chat import (CALLS, CUT_OFF, DONE, REFUSED, Answer, Call,
                        ModelError, Part, Reply, Tokens, Tool)

_CACHE = {"type": "ephemeral"}

# Seconds to wait before asking again when the API is busy, unless it says how
# long. A lost connection is left to the caller: that request may have cost
# money, which the SDK's own retries would hide.
_WAITS = (2, 8, 30, 60)
_LONGEST_WAIT = 120

_ENDED = {"end_turn": DONE, "stop_sequence": DONE, "tool_use": CALLS,
          "refusal": REFUSED}

# A key for unshelve alone. It goes before what the SDK finds by itself, which
# every program on the computer shares.
OWN_KEY = "UNSHELVE_ANTHROPIC_API_KEY"

_SIGN_IN = ("No sign-in for the Claude API was found, or it is not valid. "
            f"Set {OWN_KEY} to an API key that only unshelve uses, and open a "
            "new terminal. Or sign in with \u201cant auth login\u201d (a Claude "
            "Console account; "
            "the program ant is at github.com/anthropics/anthropic-cli/"
            "releases), or set ANTHROPIC_API_KEY, which other programs use "
            "too.")


@lru_cache(maxsize=1)
def _client() -> anthropic.Anthropic:
    # With no key of its own (None), the SDK looks for the shared ones
    return anthropic.Anthropic(
        api_key=os.environ.get(OWN_KEY, "").strip() or None, max_retries=4)


class ClaudeChat:
    def __init__(self, model: str, effort: str, instructions: str,
                 tools: list[Tool], parts: list[Part]) -> None:
        self._request = {
            "model": model,
            "output_config": {"effort": effort},
            "system": [{"type": "text", "text": instructions,
                        "cache_control": _CACHE}],
            "tools": [{"name": tool.name, "description": tool.description,
                       "input_schema": tool.schema} for tool in tools],
            "cache_control": _CACHE,    # moves on with the conversation
        }
        self._messages: list[dict] = [
            {"role": "user", "content": _blocks(parts)}]

    def count(self) -> int:
        with _errors():
            return _client().messages.count_tokens(
                messages=self._messages, **self._request).input_tokens

    def send(self, most_output: int) -> Reply:
        with _errors(sending=True):
            message = self._create(most_output)
        if message.content:     # unchanged, with the model's thinking
            self._messages.append({"role": "assistant",
                                   "content": message.content})
        usage = message.usage
        return Reply(
            _ENDED.get(message.stop_reason, CUT_OFF),
            "\n".join(b.text for b in message.content if b.type == "text"),
            [Call(b.id, b.name, b.input) for b in message.content
             if b.type == "tool_use"],
            Tokens(usage.input_tokens, usage.cache_creation_input_tokens or 0,
                   usage.cache_read_input_tokens or 0, usage.output_tokens))

    def _create(self, most_output: int):
        client = _client().with_options(max_retries=0)
        for wait in (*_WAITS, None):
            try:
                return client.messages.create(
                    messages=self._messages, max_tokens=most_output,
                    **self._request)
            except (anthropic.RateLimitError,
                    anthropic.InternalServerError) as exc:   # not billed
                if wait is None:
                    raise
                time.sleep(min(_asked_wait(exc) or wait, _LONGEST_WAIT))

    def answer(self, answers: list[Answer]) -> None:
        self._messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": answer.call.id,
             "content": _blocks(answer.parts), "is_error": answer.wrong}
            for answer in answers]})

    def say(self, text: str) -> None:
        self._messages.append({"role": "user", "content": _blocks([text])})


def _asked_wait(exc: anthropic.APIStatusError) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after", ""))
    except ValueError:
        return None


def _blocks(parts: list[Part]) -> list[dict]:
    return [{"type": "text", "text": part} if isinstance(part, str) else
            {"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": base64.standard_b64encode(part).decode()}}
            for part in parts]


@contextmanager
def _errors(sending: bool = False):
    try:
        yield
    except (anthropic.AuthenticationError,
            anthropic.PermissionDeniedError) as exc:
        raise ModelError(f"{_SIGN_IN} The API says: {exc.message}") from exc
    except anthropic.CredentialsError as exc:   # a sign-in that can't be read
        raise ModelError(f"{_SIGN_IN} The sign-in on this computer: "
                         f"{exc}") from exc
    except anthropic.NotFoundError as exc:
        raise ModelError(f"The Claude API doesn't know this model: "
                         f"{exc.message}") from exc
    except anthropic.RateLimitError as exc:
        raise ModelError(f"The Claude API's rate limit is reached. Go on "
                         f"later. It says: {exc.message}") from exc
    except anthropic.APIStatusError as exc:
        raise ModelError(f"The Claude API refused a request "
                         f"({exc.status_code}): {exc.message}") from exc
    except anthropic.APIConnectionError as exc:     # or timed out
        raise ModelError("The Claude API can't be reached. Check the internet "
                         "connection.", maybe_billed=sending) from exc
    except (anthropic.AnthropicError, TypeError) as exc:
        # The SDK found no credentials to send
        if "auth" in str(exc).lower() or "credential" in str(exc).lower():
            raise ModelError(_SIGN_IN) from exc
        raise
