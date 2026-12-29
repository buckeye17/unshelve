"""The tools of agent.commands, as the built-in agent gets them for one job.

The book is filled in, and what changes a page works only on the page the job
is about: a model that mixes up two pages gets told, instead of changing the
wrong one. Whatever goes wrong in a tool is an answer to the model, which can
then do something else.
"""
from __future__ import annotations

import inspect
from functools import lru_cache

from pydantic import ConfigDict, ValidationError, create_model

from agent import commands
from agent.chat import Answer, Call, Tool

# These may be about another page: a missing scan is raised on the last page
# before the gap
_ANY_PAGE = {commands.raise_issue}


# The book is filled in, and the user is not there to ask for anything
_NOT_OFFERED = ("book", "asked")


@lru_cache(maxsize=None)
def _arguments(command):
    """The command's arguments, as a model that checks them."""
    fields = {
        p.name: (p.annotation,
                 ... if p.default is inspect.Parameter.empty else p.default)
        for p in inspect.signature(command, eval_str=True).parameters.values()
        if p.name not in _NOT_OFFERED}
    return create_model(command.__name__, __config__=ConfigDict(
        extra="forbid", coerce_numbers_to_str=True), **fields)


def _without_titles(schema):
    """Pydantic names every argument a second time as its title."""
    if isinstance(schema, dict):
        return {key: {name: _without_titles(one) for name, one in value.items()}
                if key == "properties" else _without_titles(value)
                for key, value in schema.items() if key != "title"}
    if isinstance(schema, list):
        return [_without_titles(one) for one in schema]
    return schema


def as_tool(command) -> Tool:
    return Tool(command.__name__, " ".join(inspect.getdoc(command).split()),
                _without_titles(_arguments(command).model_json_schema()))


class Toolbox:
    """*pages*: the positions that may be changed; None: every page.
    *broken* collects errors in unshelve itself, for the user."""

    def __init__(self, book: str, offered, pages: set[int] | None = None,
                 ) -> None:
        self.book, self.pages = book, pages
        self.offered = {command.__name__: command for command in offered}
        self.broken: list[str] = []

    def tools(self) -> list[Tool]:
        return [as_tool(command) for command in self.offered.values()]

    def use(self, call: Call) -> Answer:
        try:
            result = self._run(call)
        except commands.EXPECTED as exc:
            return Answer(call, [str(exc)], wrong=True)
        except ValidationError as exc:
            return Answer(call, ["\n".join(
                f"{'.'.join(map(str, e['loc'])) or call.name}: {e['msg']}"
                for e in exc.errors())], wrong=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.broken.append(f"{call.name}: {error}")
            return Answer(call, [f"Error in unshelve: {error}. Do without "
                                 f"this, or raise an issue."], wrong=True)
        if isinstance(result, commands.Picture):
            return Answer(call, [result.text, result.jpeg])
        return Answer(call, [result])

    def _run(self, call: Call):
        command = self.offered.get(call.name)
        if command is None:
            raise commands.Refused(f"There is no tool {call.name}. There are: "
                                   f"{', '.join(self.offered)}.")
        given = _arguments(command).model_validate(call.arguments)
        arguments = {name: getattr(given, name)
                     for name in type(given).model_fields}
        self._check_page(command, arguments)
        return command(self.book, **arguments)

    def _check_page(self, command, arguments: dict) -> None:
        if self.pages is None or command in commands.READ_ONLY | _ANY_PAGE \
                or command is commands.read_text:
            return
        project = commands.read_book(self.book)
        if command is commands.close_issue:
            issue = commands.find_issue(project, arguments["issue"])
            named = {commands._page(project, issue["page"])[0]}
        elif "page" in arguments:
            named = {commands._page(project, arguments["page"])[0]}
        elif "pages" in arguments:
            named = {i for i, _ in commands._pages(project,
                                                   arguments["pages"])}
        else:
            named = set()
        if named - self.pages:
            only = ", ".join(f"p.{i}" for i in sorted(self.pages))
            raise commands.Refused(
                f"This is about {only}: leave the other pages as they are. "
                f"If something is wrong with one of them, use raise_issue.")
