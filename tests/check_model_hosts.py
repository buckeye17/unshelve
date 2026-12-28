"""Ask models one small thing each, to see whether their hosts work as
agent.openai_style expects. This costs real money, about a cent a model.

    python -m tests.check_model_hosts [<model> ...]

With no names, all models in agent/prices.json that are not Claude's. Each has
to read a number off a picture and report it with a tool, twice: the second
time the instructions should come from the cache. Prints the token counts as
the host reported them, next to what unshelve makes of them.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from agent import costs, jobs, openai_style
from agent.calibrate import _SmokeBox, _number_picture
from agent.chat import ModelError, open_chat
from agent.conversation import converse
from agent.costs import Limit, OverLimit, Spending

_MOST = 0.10        # dollars for one model


def check(model: str, effort: str = "medium") -> str:
    price = costs.price_of(model)
    spending = Spending(price, effort, [Limit("this check", _MOST)])
    # As long as a real job's, or there is nothing to put into the cache
    instructions = next(iter(jobs.FAMILIES.values())).instructions() \
        + "\n\nThis time only follow the instruction. Use the tool."
    lines = [model]
    try:
        for time in (1, 2):
            box = _SmokeBox()
            chat = open_chat(price.provider, model, effort, instructions,
                             box.tools(), [
                "Report the number in this picture with the tool.",
                _number_picture(box.number)])
            send, seen = chat.send, []

            def watched(most: int):
                guess = chat.count()
                reply = send(most)
                seen.append(f"    guessed {guess}, {reply.tokens}, "
                            f"{reply.ended}")
                return reply
            chat.send = watched
            outcome = converse(chat, box, spending, {
                "book": "(host check)", "job": "smoke", "page": None},
                Limit("this job", _MOST), 4)
            right = "right" if box.told == box.number else \
                f"WRONG: {box.told} instead of {box.number}"
            lines += [f"  time {time}: {right}, {outcome.ended}, "
                      f"${outcome.cost:.5f}", *seen]
    except (ModelError, OverLimit) as exc:
        lines.append(f"  FAILED: {exc}")
    return "\n".join(lines)


def main() -> None:
    names = sys.argv[1:] or [m for m in costs.models() if costs.price_of(
        m).provider in openai_style.HOSTS]
    with ThreadPoolExecutor(len(names)) as pool:
        # As they come: one slow model shouldn't hide the others
        for report in as_completed([pool.submit(check, n) for n in names]):
            print(report.result(), flush=True)


if __name__ == "__main__":
    main()
