"""One job for a model: ask, carry out the tools it calls, and go on until it
is done or a limit is reached."""
from __future__ import annotations

import math
import time
from typing import Callable, NamedTuple

from agent.chat import CALLS, DONE, REFUSED, Chat, ModelError, Reply
from agent.costs import MOST_OUTPUT, Limit, OverLimit, Spending
from agent.toolbox import Toolbox

# The providers call their token counts estimates
_COUNT_MARGIN = 1.02

# How often a call is made again after the connection was lost, and after how
# many seconds
_WAITS = (5, 30)

FINISHED = "finished"


class Outcome(NamedTuple):
    ended: str      # FINISHED, or why it did not finish, for the user
    text: str       # the model's last words
    steps: int
    cost: float


def converse(chat: Chat, toolbox: Toolbox, spending: Spending, about: dict,
             limit: Limit, most_steps: int,
             left: Callable[[], str | None] = lambda: None) -> Outcome:
    """*limit* is the one for this job. *left* says what still has to be done
    when the model thinks it is finished; it is told so once. Raises OverLimit
    for the limits of the whole run, and ModelError."""
    text, cached, reminded = "", 0, False
    before = limit.spent

    def outcome(ended: str, steps: int) -> Outcome:
        return Outcome(ended, text, steps, limit.spent - before)

    for step in range(1, most_steps + 1):
        tokens = math.ceil(chat.count() * _COUNT_MARGIN)
        try:
            reply, allowed = _send(chat, tokens, cached, spending, about,
                                   limit)
        except OverLimit as exc:
            if exc.limit is limit:
                return outcome(f"it reached the limit of ${limit.amount:.2f} "
                               f"for {limit.name}", step - 1)
            raise
        spending.add(reply.tokens, about, limit, reply.ended)
        text, cached = reply.text or text, reply.tokens.input
        if reply.ended == CALLS:
            chat.answer([toolbox.use(call) for call in reply.calls])
        elif reply.ended == DONE:
            todo = left()
            if not todo:
                return outcome(FINISHED, step)
            if reminded:
                return outcome(f"it stopped with something left to do: {todo}",
                               step)
            reminded = True
            chat.say(f"Not finished yet: {todo}")
        elif reply.ended == REFUSED:
            return outcome("the model declined to work on it", step)
        else:
            return outcome("its answer was cut off" + (
                " by the spending limit" if allowed < MOST_OUTPUT else ""),
                step)
    return outcome(f"it did not get done in {most_steps} steps", most_steps)


def _send(chat: Chat, tokens: int, cached: int, spending: Spending,
          about: dict, limit: Limit) -> tuple[Reply, int]:
    """The reply, and how much it was allowed to write."""
    for wait in (*_WAITS, None):
        allowed = spending.most_output(tokens, cached, limit)
        try:
            return chat.send(allowed), allowed
        except ModelError as exc:
            if not exc.maybe_billed:
                raise
            spending.add_lost(tokens, allowed, about)
            if wait is None:
                raise
            time.sleep(wait)
