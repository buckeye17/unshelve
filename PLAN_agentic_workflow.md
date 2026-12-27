# Plan: agent-run book processing

**Date:** 2026-12-27
**Status:** steps 1 and 2 of the order of work are built.

You give an agent a folder of scans. It uses unshelve's tools to produce the PDF, EPUB and
text files, and raises in the web app what it can't settle itself.

## Decisions

| Topic | Decision |
|---|---|
| Starting a run | From the web app, or from a coding agent through a CLI or MCP server |
| Models | Claude, Gemini, or an open-weight model on any American host with an OpenAI-style API |
| Jobs | Resolve pages in Review, catch defects nobody flagged, structure the book, proofread the text |
| Sent to the model | Page images and text |
| Autonomy | Make reversible fixes and log them. Raise doubts, and always raise missing or duplicate scans |
| Proofreading | Apply character-level fixes. Raise larger ones with a recommended correction, which you accept or replace with your own |
| Exports | None until every raised problem is settled |
| Defects in unshelve itself | A coding agent may fix them and commit to main, once the checks below pass |
| Checks before such a commit | All tests, and a before/after comparison on the sample books with no page getting worse |
| Reprocessing | Your earlier decisions are kept. You are asked again only if the page changed enough to put one in doubt |
| Several books | A queue. A book waiting for you doesn't hold up the next |
| Pictures and tables in the EPUB | Pictures are cropped from the page. Complex tables become images |
| Where books are processed | On a local copy. Finished files are copied back to the library |
| Spending | Loose limits while testing a model, strict ones afterwards: see "Measuring what a model costs" |

## Recording versions

Each book records when it was processed, the app version and the git commit, and whether the
code had uncommitted changes. Each page records the commit too, because a fix committed during
a run leaves a book with pages from two versions.

Nothing else is stored or kept up to date per book. When you ask what has improved, an agent
compares the recorded commit with the current one and writes the report then:

    unshelve changes <book>     # commits since the book was processed, and the files they touch

The report is only as good as the commit messages, so each message should say what changes in
the output, as they do now.

## What has to change in the app

- **Shared state.** Accepted blanks and "Mark reviewed" are only in the browser until Save is
  clicked. Decisions have to go to disk at once, through one module used by the web app, CLI and
  MCP server. Only one of them may change a book at a time.
- **Logic out of the callbacks.** Opening a book, starting a run and exporting live in
  `callbacks/`. They move to plain functions that every caller uses.
- **Text corrections.** `ImageCache.save_processed` deletes a page's OCR file when its image is
  replaced. Corrections are stored separately, and applied again or raised after reprocessing.
- **Issues.** A new record per problem: page, kind, what the agent saw, what it recommends, its
  state and your answer. The web app gets a list of them. For text, it shows the printed line
  next to the recommended correction and a field for your own.
- **EPUB.** Real chapters, linked footnotes, no running headers, and paragraphs joined across
  pages. Today every scan is its own "Page N" chapter.

### Built in step 1

| Module | What it does |
|---|---|
| `store/book.py` | Opens a book, and saves each decision to the project file at once. Every caller goes through it |
| `store/lock.py` | One writer per book, across processes. The lock ends with the process that holds it |
| `pipeline/edits.py` | Changes to one page: another tool, a value, back to automatic |
| `runtime.submit_pipeline` | Starts a run with the settings on disk, and holds the lock until it ends |
| `exporters/run.py` | Exports a book, reading missing text first |
| `version.py` | The commit and app version, kept per book (`processed`) and per page (`commit`) |

### Built in step 2

| Module | What it does |
|---|---|
| `agent/commands.py` | The agent's tools, defined once: look at pages, read text, change a step, mark blanks, accept, process, export. The built-in agent of step 5 gets the same ones |
| `agent/pictures.py` | Pictures for a model, with rulers in pixels of the full image, and sheets of 12 pages |
| `agent/guide.md` | How to take a book to finished files, and what is left to you |
| `cli.py`, `unshelve.bat` | The command line: `unshelve status <book>`. `unshelve --help` lists the rest |
| `mcp_server.py`, `.mcp.json` | The MCP server. It uses changed code from the next call on |
| `store/journal.py` | Every change an agent makes and why, in `journal.unshelve.jsonl` next to the project file |
| `callbacks/watch_callbacks.py` | The web app shows what others change in the open book, and says when it needs a restart to use new code |
| `AGENTS.md` | Instructions for coding agents, with the checks before a commit to unshelve |

What holds until step 3 adds issues:

- **Review is the list of issues.** An agent's export is refused while a page waits there. What
  the agent can't settle, you accept or fix in the web app. The web app's own export isn't
  restricted.
- An agent can't accept a page that was scanned twice. For a missing scan, the guide says to leave
  the page to you.
- A fault that nothing flagged and the agent can't fix has no place in the web app yet. The agent
  tells you in its report.

**The test:** on 2026-12-27 a coding agent that knew only `AGENTS.md` and the guide took the first
16 scans of *Elect in the Son* to a searchable PDF. What it stumbled over in the tools and the
guide is fixed. It also found three defects in the processing, fixed since:

- The automatic crop shaved letters at the edge without a warning. It now takes in whole letters,
  dots and rules, and a page whose crop still runs through ink goes to Review as "ink on the crop
  edge". Grey print that is cut is reported, not taken in.
- A column of numbers beside the text, as on a contents page, was taken for a hand or a page
  number. It counts as text now, for the crop and for the margins.
- A single digit at the very edge of the crop was not seen by the text detector. The outermost
  line is now searched for one. Unnumbered pages at the start of a book are inferred when the
  count, followed back, makes the first scan page 1; otherwise they stay "order unconfirmed".

Still open: print that lies wholly outside the crop isn't flagged.

Copying a book from the library and the finished files back is up to the agent for now; the queue
of step 7 will do it.

## How the built-in agent works

- The pipeline runs first, without a model. The agent only does what needs judgement.
- Each page or job gets its own short conversation, never one for the whole book. A model is
  sent the whole conversation again on every step, so a long one would pay for old page
  images over and over.
- The tools are the same as those of the MCP server: look at a page, read its text and
  settings, change a stage, mark a blank, correct text, set the structure, raise an issue.
- Each provider has a thin adapter built on its own SDK. It translates tools, images and token
  counts, and nothing else.
- Every call is logged with its book, page, job, model, token counts and cost.

## Measuring what a model costs

### Why not one number per page

A clean page is looked at once. A flagged one may take several looks and fixes. Some work, such
as finding the chapters, is done once per book. So four numbers are measured per model:

    book cost = per-book work
              + clean pages   × cost of a clean page
              + flagged pages × cost of a flagged page
              + text pages    × cost of proofreading a page

In the nine books already processed, 159 of 2,519 pages (6%) were flagged. The pipeline
finds the flagged pages before the model is called, so every book gets its own estimate
before any money is spent.

### Known in advance

Finished pages are about 2,365 × 3,508 pixels. Claude shrinks that to its limit of 4,784 tokens
per image. Looking **once** at each page of an average book (280 pages) costs, for the images
alone:

| Model | Price per million input tokens | One page | 280 pages |
|---|---|---|---|
| Claude Opus 5.6 | $4.00 | $0.019 | $5.36 |
| Claude Sonnet 5.6 | $2.00 | $0.010 | $2.68 |
| Claude Haiku 5.5 | $0.10 | $0.0005 | $0.13 |

This is the least it can cost, not an estimate. Instructions, answers, the model's thinking
(billed as output, at five times the input price for these models) and repeated looks come on
top. Those can only be measured. Smaller images cost less: at half the width and height a page
is about 2,700 tokens. The tests show which jobs still work at that size.

Other providers count images differently, so their numbers come from the test as well.

### The test

`unshelve calibrate --model <name>` runs these steps and stops if one fails or reaches its cap.
The caps are starting points.

| Step | What runs | What it tells us | Cap |
|---|---|---|---|
| 1. Count | Claude's and Gemini's token counters on the real requests. No answer is generated | Input tokens per page. Skipped for hosts without a counter | None needed |
| 2. Smoke test | 5 pages | Whether the model sees images, calls tools properly and reports its token use | $1 |
| 3. Test set | About 40 fixed pages, the flagged ones twice | Cost of each kind of page, how much it varies, and quality | $10 |
| 4. Whole book | One complete book | Per-book work, and how close the estimate was | 3 × the estimate from step 3 |

The test set stays the same for every model, so results can be compared:

- 15 ordinary text pages in a row, for joining paragraphs and footnotes
- 10 flagged pages: crops, possible blanks, a cover, a duplicate scan
- 15 difficult ones: chapter openings, contents, index, footnotes, highlighting, pictures

**Quality is scored in the same run**, because a cheap model that raises everything or miscorrects
text saves nothing. There are already 23 hand-made transcriptions and a file of blank-page
labels to score against; the right answers for the other pages have to be written down once.
The result per model:

- Cost per clean, flagged and proofread page: the median and the expensive end
- Problems found, missed and falsely reported
- Text errors corrected, and errors introduced
- Estimated cost of an average book

Costs come from the token counts in each response, times a price table in the settings that
records when each price was checked. After step 4 they are compared with the provider's own
bill. If the two differ by more than 5%, the price table or the counting is wrong and gets fixed
before any limit is set.

### Limits afterwards

| Limit | Set to | When it is reached |
|---|---|---|
| Per page | 1.5 × the cost of the most expensive 5% of its kind | The page is raised as an issue and the agent moves on |
| Per book | 1.5 × that book's own estimate | The run pauses and asks you. Finished work is kept |
| Per month | An amount you choose | The queue stops |

- Before each call, the agent adds the most that call could cost to what is already spent. If
  that is over the limit, the call isn't made, so a limit can't be overshot.
- "Loose" during testing never means none. The caps above and a maximum number of steps per page
  always apply, so a model stuck in a loop stops.
- A second safeguard sits outside unshelve. Claude workspaces can have a monthly spending limit
  in the Console. Whether the other providers offer one is checked when they are added.
- The test is repeated when the model, the instructions, the image size or a price changes. The
  measured costs of real books show when the numbers have drifted.

**Savings to try during the test:** smaller images for the look-over, a cheaper model for clean
pages with a stronger one for flagged pages, and Claude's batch processing, which halves the
price of jobs that need only one answer per page and can wait.

**Coding agents are not covered.** They call the model themselves, so unshelve can't see or limit
their spending. It can log which pages and tools they used. For the cost, use the agent's own
report, and set limits there.

## Order of work

| # | Step | Done when |
|---|---|---|
| 1 (built) | Shared state on disk, versions, logic out of the callbacks | The web app works as before, and nothing is lost if the browser closes before Save |
| 2 (built) | CLI and MCP server | A coding agent takes a sample book from scans to PDF without the web app |
| 3 | Issues and the review list in the web app, text corrections | You can settle every kind of issue, and reprocessing keeps your answers |
| 4 | EPUB structure | A sample book has its real chapters and working footnotes |
| 5 | Built-in agent with Claude, cost log, limits, `calibrate` | One model is measured, and a book finishes within 25% of its estimate |
| 6 | Gemini and OpenAI-style hosts | Each passes the same test, with its results next to Claude's |
| 7 | Starting runs and the queue in the web app | Several books run unattended, and only their issues wait for you |

You can already try the workflow with a coding agent: start it in this repository and give it the
folder of a book.

## To check when the work gets there

- **Data retention:** Claude Opus 5.6 needs 30-day data retention. Check the terms of the other
  providers before sending them pages.
- **Open-weight models:** on 2026-12-27, Together AI listed seven models that read images and call
  tools, from $0.15 to $3.00 per million input tokens. Such lists change often.
- **Gemini prices:** not confirmed for this plan, as Google's pricing page didn't load.

Sources, read 2026-12-27: [Claude image sizes and token costs](https://platform.claude.com/docs/en/build-with-claude/vision),
[Claude workspace limits](https://platform.claude.com/docs/en/manage-claude/workspaces),
[Claude batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing),
[Gemini token counting](https://ai.google.dev/gemini-api/docs/tokens),
[Together AI models](https://docs.together.ai/docs/serverless/models).
