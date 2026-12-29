# unshelve, for coding agents

unshelve turns a folder of book page scans into a clean PDF, EPUB or text file.

## Processing a book

Use the MCP server `unshelve` (set up in `.mcp.json`) or the command line; both have the same
tools. Start with the guide: the tool `guide`, or

    uv run python cli.py guide

`uv run python cli.py --help` lists the commands. On Windows, `unshelve.bat <command>` works from
any folder. To register the MCP server for an agent that is started elsewhere, the command is

    uv run --project <this folder> python <this folder>/mcp_server.py

A book takes minutes: run `process` in the background if your shell has a time limit. The MCP
server's processing ends with your session; the command line's ends with the command. Finished
pages are kept either way.

The commands `run`, `estimate`, `calibrate` and `spending` are for unshelve's own agent, which does the
same work with a model of its own. `run` and `calibrate` spend the user's money: only start them when
the user asks for it. The same goes for the queue in the web app, once it is started.

## Changing unshelve

If a book comes out wrong because of a defect in unshelve, you may fix the code. Fix the cause
for every book, not the one page.

- Before committing: all tests pass, and a before/after comparison on the sample books
  (`tests/test_images/`, and books processed earlier) shows no page getting worse.
  `tests/compare_crops.py`, `tests/check_*.py` and `tests/compare_ocr.py` do that for the parts
  they name. `tests/compare_books.py` compares whole books that two versions processed.
  For the EPUB, `tests/check_epub.py` checks the file and `tests/compare_epubs.py` its words.
  `tests/compare_notes.py` compares the footnotes that two versions find.
  `tests/check_queue.py` takes sample books through the queue with a scripted model, for free, and
  `tests/check_setup.py` a book through a run that begins with choosing its tools and settings.
- Commit to `main` and push. The message says what changes in the output: `unshelve changes <book>`
  shows it to the user to decide which books to process again.
- Commit before processing a book for real. Pages made by code with uncommitted changes are
  marked `-dirty`, and nobody can tell later what made them.
- The MCP server uses changed code from the next call on. The web app needs a restart, and says so.
- After changing the guide, the tools or `agent/jobs.py`, the measured costs of the built-in agent are
  out of date. Tell the user, who decides whether to measure again.
- Test scripts belong in `tests/`. Never commit page scans.
- New controls in the web app use Dash Mantine Components.

    uv run python -m tests.run_all

runs all tests in groups at the same time; `uv run python -m pytest tests/test_<name>.py -q` runs one file.

`PLAN_agentic_workflow.md` has the plan for agent-run books and what is built so far; `PRD.MD`
describes the app.
