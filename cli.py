"""The command line: what agent.commands offers, one command each, and the
commands of unshelve's own agent (agent.own).

    unshelve status "C:\\Books\\My Book"
    unshelve change-step "C:\\Books\\My Book" 12 crop --values crop_box=10,20,900,1400 --why "..."

(unshelve.bat runs this file; "uv run python cli.py" does the same.)
"""
from __future__ import annotations

import argparse
import inspect
import json
import multiprocessing
import os
import sys
import time
from datetime import datetime
from pathlib import Path

_SAY_EVERY = 15     # seconds between lines about a job that goes on


def _value(text: str):
    """A number, true/false, a list written as 1,2,3, or else the text."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        return json.loads(f"[{text}]") if "," in text else text
    except ValueError:
        return text


def _pair(text: str) -> tuple[str, object]:
    name, equals, value = text.partition("=")
    if not equals:
        raise argparse.ArgumentTypeError(f"{text!r} is not name=value")
    return name, _value(value)


def _numbers(text: str) -> list[int]:
    return [int(part) for part in text.split(",")]


def build_parser() -> argparse.ArgumentParser:
    """One subcommand per command, from its signature: what it needs is
    positional, choices are options."""
    from agent.commands import TOOLS
    from agent.own import OWN
    parser = argparse.ArgumentParser(
        prog="unshelve", description="Turn page scans into a clean book. "
        "Agents: start with the command guide.")
    subs = parser.add_subparsers(dest="command", required=True,
                                 metavar="command")
    for command in TOOLS + OWN:
        doc = " ".join(inspect.getdoc(command).split()).replace("%", "%%")
        sub = subs.add_parser(
            command.__name__.replace("_", "-"), description=doc,
            help=doc.split(". ")[0].split(": ")[0].rstrip("."))
        sub.set_defaults(run=command)
        for p in inspect.signature(command, eval_str=True).parameters.values():
            _add_argument(sub, p)
        if command.__name__ in ("look", "sheet", "sample", "try_step"):
            sub.add_argument("--out", type=Path, help="where to save the "
                             "picture (default: in the book's .unshelve "
                             "folder)")
    return parser


def _add_argument(sub: argparse.ArgumentParser, p: inspect.Parameter) -> None:
    kind = str(p.annotation)
    required = p.default is inspect.Parameter.empty
    options: dict = {}
    if kind in ("<class 'bool'>", "bool | None"):
        # --enabled / --no-enabled; a plain flag where the default is off
        options = {"action": argparse.BooleanOptionalAction
                   if p.default is None else "store_true"}
    elif "dict" in kind:
        options = {"nargs": "+", "type": _pair, "metavar": "NAME=VALUE"}
    elif "list[int]" in kind:
        options = {"type": _numbers, "metavar": "LEFT,TOP,RIGHT,BOTTOM"}
    elif "list[str]" in kind:
        options = {"nargs": "*", "metavar": p.name.upper().rstrip("S")}
    elif kind.startswith("typing.Literal"):
        options = {"choices": p.annotation.__args__}
    elif kind in ("<class 'int'>", "int | None"):
        options = {"type": int}
    elif "float" in kind:
        options = {"type": float, "metavar": "DOLLARS"}
    if required and p.kind is not inspect.Parameter.KEYWORD_ONLY:
        sub.add_argument(p.name, **options)
    else:
        sub.add_argument("--" + p.name.replace("_", "-"), required=required,
                         default=None if required else p.default, **options)


def main(argv: list[str] | None = None) -> int:
    from agent import commands, own
    from store import lock
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):      # book text goes beyond cp1252
            stream.reconfigure(encoding="utf-8", errors="replace")
    lock.holder_name = _who()

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:        # the guide names the commands as an agent's tools
        argv[0] = argv[0].replace("_", "-")
    arguments = vars(build_parser().parse_args(argv))
    arguments.pop("command")
    command, out = arguments.pop("run"), arguments.pop("out", None)
    for name, value in arguments.items():
        if isinstance(value, list) and value and isinstance(value[0], tuple):
            arguments[name] = dict(value)
    try:
        result = command(**arguments)
        if isinstance(result, bool):    # it has said all there is to say
            return 0 if result else 1
        if isinstance(result, commands.Picture):
            path = _save(result, command.__name__, arguments, out)
            result = f"{result.text}\nPicture: {path}"
        print(result, flush=True)
        if command in (commands.process, commands.export):
            return _follow()
    except own.EXPECTED as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if command not in own.OWN:
            raise
        print("Stopped. What is finished is kept.", file=sys.stderr)
        return 1
    return 0


def _who() -> str:
    """Whom the journal names. Coding agents set such variables for the
    commands they run; UNSHELVE_BY is for those that don't."""
    if os.environ.get("UNSHELVE_BY"):
        return os.environ["UNSHELVE_BY"]
    agent = os.environ.get("AI_AGENT") or (
        os.environ.get("CLAUDECODE") and "Claude Code")
    return f"a coding agent ({agent})" if agent else "the command line"


def _save(result, command: str, arguments: dict, out: Path | None) -> Path:
    if out is None:
        from agent.commands import _folder
        name = "_".join(str(arguments[key]) for key in
                        ("page", "view", "pages", "region")
                        if arguments.get(key)) or command
        if command in ("sample", "try_step"):   # one after the other
            name = f"{command}_{datetime.now():%H%M%S}"
        name = "".join(c if c.isalnum() or c in "-." else "_" for c in name)
        out = Path(_folder(arguments["book"])) / ".unshelve" / "views" \
            / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(result.jpeg)
    return out.resolve()


def _follow() -> int:
    """Report on the job until it ends. Ctrl+C stops the processing and keeps
    the finished pages."""
    from agent.commands import job
    from runtime import cancel_pipeline
    said, said_at = "", 0.0
    while True:
        try:
            running, text = job()
            if not running:
                print(text, flush=True)
                return 0 if text.startswith(("Finished", "Exported")) else 1
            step = text.partition(":")[0]
            if step != said:
                print(f"{step}…", flush=True)
                said, said_at = step, time.monotonic()
            elif time.monotonic() - said_at > _SAY_EVERY:
                print(text, flush=True)
                said, said_at = step, time.monotonic()
            time.sleep(0.3)
        except KeyboardInterrupt:
            print("Stopping…", flush=True)
            cancel_pipeline()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
