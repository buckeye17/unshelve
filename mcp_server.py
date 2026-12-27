"""MCP server: a coding agent works on books with the tools of agent.commands.

    uv run python mcp_server.py        (speaks MCP over stdin and stdout)

The tools run in a process of their own. It keeps the text recognition loaded
from one call to the next, and is replaced when unshelve's code has changed:
an agent that fixes unshelve while working on a book then uses the fix at
once, without starting a new session.
"""
from __future__ import annotations

import inspect
import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import anyio
import anyio.to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from agent import commands
from version import app_version, source_stamp

_INSTRUCTIONS = """\
unshelve turns a folder of page scans into a clean PDF, EPUB or text file. \
Read the tool guide before working on a book. Processing and exporting run in \
the background: follow them with progress. They stop when this session ends, \
and finished pages are kept."""


# ── The process that does the work ────────────────────────────────────────────

def _start(client: str) -> None:
    from pipeline.runner import end_with_parent
    from store import lock
    from version import loaded_commit
    end_with_parent()
    lock.holder_name = f"a coding agent ({client})" if client \
        else "a coding agent"
    loaded_commit()     # now, while it is the code this process has loaded


def _run(name: str, arguments: dict) -> tuple[str, object]:
    """("ok", the command's result) or ("refused", why)."""
    from agent import commands
    try:
        return "ok", getattr(commands, name)(**arguments)
    except commands.EXPECTED as exc:
        return "refused", str(exc)


class Worker:
    def __init__(self) -> None:
        self.client = ""
        self._pool: ProcessPoolExecutor | None = None
        self._stamp = 0
        self._starting = anyio.Lock()

    async def call(self, name: str, **arguments):
        async with self._starting:
            await self._renew()
            job = self._pool.submit(_run, name, arguments)
        try:
            outcome, result = await anyio.to_thread.run_sync(
                job.result, abandon_on_cancel=True)
        except BrokenProcessPool as exc:
            self._pool = None
            raise ToolError("The process that does the work ended "
                            "unexpectedly. Call status to see how far the "
                            "book is, and go on from there.") from exc
        except Exception as exc:
            # An agent that may repair unshelve needs to know what broke
            cause = f"\n{exc.__cause__}" if exc.__cause__ else ""
            raise ToolError(f"Error in unshelve: {type(exc).__name__}: {exc}"
                            f"{cause}") from exc
        if outcome == "refused":
            raise ToolError(result)
        return result

    async def _renew(self) -> None:
        """Start the process, or replace it if it runs old code. Not in the
        middle of a job, which would be lost."""
        stamp = await anyio.to_thread.run_sync(source_stamp)
        if self._pool is not None and stamp != self._stamp:
            try:
                (busy, _) = (await anyio.to_thread.run_sync(
                    self._pool.submit(_run, "job", {}).result))[1]
            except Exception:       # it is of no use any more
                busy = False
            if busy:
                return
            await anyio.to_thread.run_sync(self._pool.shutdown)
            self._pool = None
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=1, initializer=_start, initargs=(self.client,))
            self._stamp = stamp


# ── The tools ─────────────────────────────────────────────────────────────────

server = MCPServer("unshelve", instructions=_INSTRUCTIONS,
                   version=app_version() or "")
_worker = Worker()


def _tool(command):
    """The command as a tool: same name, arguments and description, run by the
    worker."""
    async def tool(ctx: Context, **arguments):
        params = ctx.session.client_params
        if params:
            _worker.client = params.client_info.name
        if command is commands.progress:
            return await _progress(**arguments)
        result = await _worker.call(command.__name__, **arguments)
        if isinstance(result, commands.Picture):
            return [result.text, Image(data=result.jpeg, format="jpeg")]
        return result

    signature = inspect.signature(command, eval_str=True)
    own = inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY,
                            annotation=Context)
    tool.__signature__ = signature.replace(
        parameters=[*signature.parameters.values(), own],
        return_annotation=inspect.Signature.empty)
    tool.__annotations__ = {
        **{p.name: p.annotation for p in signature.parameters.values()},
        "ctx": Context}
    tool.__name__ = tool.__qualname__ = command.__name__
    tool.__doc__ = command.__doc__
    return tool


async def _progress(seconds: int = 0) -> str:
    """commands.progress, but waiting here, so that other calls can go on."""
    end = time.monotonic() + min(seconds, 50)
    while True:
        text = await _worker.call("progress", seconds=0)
        if not text.startswith("Still running") or time.monotonic() >= end:
            return text
        await anyio.sleep(0.5)


for _command in commands.TOOLS + commands.JOB_TOOLS:
    server.tool(
        description=inspect.getdoc(_command), structured_output=False,
        annotations=ToolAnnotations(
            read_only_hint=_command in commands.READ_ONLY,
            destructive_hint=False, open_world_hint=False),
    )(_tool(_command))


if __name__ == "__main__":
    server.run()
    # The session is over. The worker, and what it has started, end with this
    # process; waiting for them would keep a run going that nobody follows.
    os._exit(0)
