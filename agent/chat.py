"""What a conversation with a model is to unshelve, whoever the provider is.

Each provider has a thin adapter (agent.claude, agent.gemini,
agent.openai_style). It translates instructions, pictures, tools and token
counts, and nothing else: what is asked, what it may cost and what the answer
means is decided outside.
"""
from __future__ import annotations

import math
from typing import NamedTuple, Protocol

# What is sent to a model: text, or a picture as a JPEG
Part = str | bytes


class Tool(NamedTuple):
    name: str
    description: str
    schema: dict        # JSON schema of its arguments


class Call(NamedTuple):
    id: str
    name: str
    arguments: dict


class Answer(NamedTuple):
    """What a tool gave back."""
    call: Call
    parts: list[Part]
    wrong: bool = False


class Tokens(NamedTuple):
    """As the provider bills them."""
    fresh: int = 0      # input at the full price
    written: int = 0    # input that was also put into the cache
    read: int = 0       # input that came from the cache
    output: int = 0     # with the model's thinking

    @property
    def input(self) -> int:
        return self.fresh + self.written + self.read


# How a reply ended. Only the calls of a reply that ended with CALLS are to be
# carried out: others may be cut short.
DONE, CALLS, CUT_OFF, REFUSED = "done", "calls", "cut off", "refused"


class Reply(NamedTuple):
    ended: str
    text: str
    calls: list[Call]
    tokens: Tokens


class ModelError(Exception):
    """The provider can't be used just now, or not like this. The text is for
    the user. *maybe_billed*: the request was sent and may have cost money,
    though no answer came."""

    def __init__(self, text: str, maybe_billed: bool = False) -> None:
        super().__init__(text)
        self.maybe_billed = maybe_billed


class Chat(Protocol):
    """One conversation. It is sent to the model anew with every step, so it
    is only ever added to."""

    def count(self) -> int:
        """The input tokens of the next send(). Where the host can't count
        them in advance, a guess that is rather too high."""

    def send(self, most_output: int) -> Reply:
        """The model's next step, with at most that many output tokens."""

    def answer(self, answers: list[Answer]) -> None:
        """What the calls of the last reply gave, all of them at once."""

    def say(self, text: str) -> None:
        """Go on after a reply without calls."""


def open_chat(provider: str, model: str, effort: str, instructions: str,
              tools: list[Tool], parts: list[Part]) -> Chat:
    if provider == "claude":
        from agent.claude import ClaudeChat
        return ClaudeChat(model, effort, instructions, tools, parts)
    if provider in ("fireworks", "together"):
        from agent.openai_style import OpenAIStyleChat
        return OpenAIStyleChat(provider, model, effort, instructions, tools,
                               parts)
    if provider == "gemini":
        from agent.gemini import GeminiChat
        return GeminiChat(model, effort, instructions, tools, parts)
    raise ModelError(f"There is no adapter for {provider}.")


# ── For the adapters ──────────────────────────────────────────────────────────

# English has about four letters to a token, other scripts fewer
_BYTES_PER_TOKEN = 3


def guess_tokens(parts: list[Part], picture: int) -> int:
    """Rather too high. *picture*: the most tokens that one can have."""
    return sum(picture if isinstance(part, bytes) else
               math.ceil(len(part.encode()) / _BYTES_PER_TOKEN) + 10
               for part in parts)


def asked_wait(exc) -> float | None:
    """The seconds after which a busy provider wants to be asked again.
    *exc*: the error of its SDK."""
    try:
        return float(exc.response.headers.get("retry-after", ""))
    except ValueError:
        return None
