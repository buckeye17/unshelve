# Plan: agent-run book processing

**Date:** 2026-12-27
**Status:** all nine steps of the order of work are built. The queue and the setup of a book were tried
with a scripted model only, not yet with a paid one. Claude Opus 5.6, Sonnet 5.6 and Haiku 5.5 are
measured, Gemini Helium, and seven cheaper models on American hosts. A whole book with Opus cost 19% less
than its estimate.

You give an agent a folder of scans. It uses unshelve's tools to produce the PDF, EPUB and
text files, and raises in the web app what it can't settle itself.

## Decisions

| Topic | Decision |
|---|---|
| Starting a run | From the web app, or from a coding agent through a CLI or MCP server |
| Image work | Since 2026-12-29: it stays with unshelve's own tools on this computer, and the agent directs it. Before a book is processed, it tries the tools on sample pages, chooses tools and settings for the whole book, and says why: see "Built in step 9" |
| Models | Claude, Gemini, or an open-weight model on any American host with an OpenAI-style API |
| Jobs | Resolve pages in Review, catch defects nobody flagged, structure the book, proofread the text |
| Sent to the model | Page images and text |
| Autonomy | Make reversible fixes and log them. Raise doubts, and always raise missing or duplicate scans |
| Proofreading | Apply character-level fixes, and put in a missing footnote number where that footnote is on the page (since 2026-12-29). Raise larger ones with a recommended correction, which you accept or replace with your own |
| Second reading | Since 2026-12-29: before you are asked about a line, the model for the pages in Review reads it from the print, without knowing the recommendation. Its reading stands, also where they differ: in 60 of 60 such lines that were compared with the print it was right. You are asked only where it can't make out the line, or where its answer doesn't fit the line. The same is done with each line of Greek or Hebrew that the proofreading corrected without asking, as 7 of 24 of these were wrong. What was read first is kept with the settled issue or in the journal, and you can take a correction back. Not done where one model does both jobs |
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
| `callbacks/shell.py` | The web app shows what others change in the open book, and says when it needs a restart to use new code |
| `AGENTS.md` | Instructions for coding agents, with the checks before a commit to unshelve |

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

### Built in step 3

| Module | What it does |
|---|---|
| `store/issues.py` | Raises issues, carries out your answers, takes them back, and checks the corrections when text is read again |
| `pipeline/book/corrections.py` | Lays the corrections over the recognised text, line by line. The recognised text itself is never changed |
| `store/questions.py`, `components/questions.py`, `callbacks/questions.py` | The questions in the web app: one at a time, alike ones together |
| `agent/commands.py` | New tools: `correct_text`, `raise_issue`, `issues`, `close_issue`, and `read_text` with line numbers |

How it works:

- **Four kinds of issue:** text, page, missing scan, duplicate scan. A page issue can also be left
  to the agent with a note, which it carries out when it goes on with the book.
- **Exports wait for issues, in the web app too.** Pages in Review hold back only an agent's export,
  as before.
- **An agent corrects up to two letters in a word itself.** Anything larger becomes an issue with
  the correction as its recommendation. A line you have settled is closed to agents, unless they
  say what new thing speaks for asking again.
- **A page can be left out of the book.** It is skipped in processing and in exports, and its scan
  stays where it is.
- **New scans are picked up** when you answer that you have added a missing one. They go in by
  name.
- **After reprocessing,** a correction is laid over the new reading. Where the line reads right by
  now, it has nothing left to do. Where it no longer clearly fits, you are asked. A page whose crop you accepted
  comes back only if it is turned by more than half a degree or a crop edge moved by more than 1%
  of the page.

**The test:** `tests/check_corrections.py` corrects every misread line of the 22 transcribed pages
(155 lines) and reads the pages again from slightly changed images. No line got worse. Of your
corrections, 153 and 154 came out right in the two variants, and you would be asked about 2 and 1.
Of an agent's, 5 would be asked about in each.

Limits: corrections need text with a place for each line, so they don't work with the OCR tool
Docling; the export says so. A line that the OCR missed entirely can't be added.

A coding agent copies a book from the library, and the finished files back, itself. The queue of step 7
does it for unshelve's own agent.

### Built in step 4

| Module | What it does |
|---|---|
| `pipeline/book/page_marks.py` | Finds the printed rules and the pictures on a finished page |
| `pipeline/book/layout.py` | Says what each printed line is: text, heading, quotation, footnote, running header, or lettering in a picture. Finds the mark in the text that each footnote belongs to |
| `pipeline/book/outline.py` | Finds the chapters, from the contents page and the pages it names, or from the look of the pages when there is none |
| `pipeline/book/blocks.py` | Makes paragraphs of the lines, across pages and pictures, and puts split words together |
| `exporters/epub_exporter.py` | Writes the EPUB: chapters nested under their parts, footnotes linked both ways, pictures with their captions, and the printed page numbers |
| `agent/commands.py` | New tools: `structure`, `set_outline`, `set_details`, `set_lines`, `set_pictures` |

How it works:

- **It is worked out at each export,** from the text with its corrections. Only what is set by hand
  is stored, in `project.unshelve.json`, and it wins over what is found.
- **Nothing is dropped silently.** A footnote without a mark in the text stays in the book without
  a link. The export names those pages, and settings that no longer fit their page.
- **Tables and formulas** become images where the agent marks them with `set_pictures`. They are
  not told from text by themselves.
- **Title, author, language and ISBN** are kept with the book. The web app shows them with the book, where you can correct them.

**The test:** four books from the library, with 1,192 scans.

| Book | Chapters found | Footnotes linked | Chapters found with the contents page hidden |
|---|---|---|---|
| Kept for Jesus | 16 of 16 | 92 of 96 | 16 |
| Calvinism and Middle Knowledge | 23 of 23 | 314 of 328 | 23 |
| Elect in the Son | 13 of 13 | 211 of 215 | 12 |
| The Book of Why | 16 of 16 | has none | 16 |

`tests/check_epub.py` and Calibre's checker find no faults in the four files.
`tests/compare_epubs.py` counts the words against the recognised text: what is missing is running
headers, page numbers, lettering in pictures and the covers.

Limits: endnotes without numbers get no
links. The structure needs text with a place for each line, so with the OCR tool Docling the pages
go in as Docling formats them.

### Built in step 5

| Module | What it does |
|---|---|
| `agent/book_run.py` | Takes a book through all its work: `unshelve run <book>` |
| `agent/jobs.py` | The four kinds of job, with their instructions (from `agent/guide.md`), tools and pictures |
| `agent/second_reading.py` | The second reading: which lines, what is asked, and its estimate |
| `agent/conversation.py`, `agent/toolbox.py` | One job: ask, carry out the tools, stop when done or at a limit. A job can only change its own page |
| `agent/chat.py`, `agent/claude.py` | What a conversation is to unshelve, and the adapter for Claude |
| `agent/costs.py`, `agent/prices.json` | Prices with the date they were checked, the log of every call, and the limits |
| `agent/calibrate.py`, `agent/test_set.json` | Measures a model on fixed pages and scores what it did |
| `agent/own.py` | The commands `run`, `estimate`, `calibrate` and `spending`. They cost money, so they are not tools of the MCP server |

How it works:

- **Four kinds of job:** a page in Review, a look at any other page, proofreading a page, and once
  per book the title and chapters. Proofreading is optional. Without it, only pages whose
  footnotes lack a mark are read, for an EPUB.
- **A run can stop at any time** and goes on where it was, also after you have settled issues. What
  is done is in `agent.unshelve.json` next to the project file.
- **What the agent doesn't finish becomes an issue:** a page that reaches its limit or its number of
  steps, or that the model declines to work on.
- **The log, the monthly limit and the measured costs** are in the folder `.unshelve` in your home
  folder, for all books together. One run works at a time, so that the limits hold.
- **The key for Claude** is read from `UNSHELVE_ANTHROPIC_API_KEY`, which no other program uses.
  Without it, the sign-in or key that all programs on the computer share is used.
- **A call that got no answer** is logged and counted with the most it can have cost.

Where it differs from the plan below:

- **The whole book of the test runs only when asked for** (`calibrate --whole-book`), as it costs many
  times more than the first three steps. Those end by saying what it would cost.
- **The limit of a page** assumes that what was just sent comes from the cache, which it nearly always
  does. The limits of the run and the month assume the worst, so they can't be overshot; a page
  can go over its own by a few cents.
- **The job for title and chapters** gets 3 times its measured cost, not 1.5, as it is measured on very
  few books.

Measured on 2026-12-28: Claude Opus 5.6 at effort medium, for $2.89.

| Kind of work | Mean cost per page |
|---|---|
| Page in Review | $0.043 |
| Any other page looked over | $0.023 |
| Page proofread | $0.047 |
| Title and chapters, per book | $0.052 |

- 52 of 54 verdicts on pages, footnotes and chapters were right. The pages in Review were judged
  alike both times.
- Of 131 misread letters it corrected 46 and introduced none. It put 12 lines to the user, all
  rightly.
- The two wrong verdicts are both about how far a page is turned. For the index page (Kept for
  Jesus, p.200) the test set was wrong: the deskew step had tilted it by about 1 degree, and the
  model put it straight. The deskew step measured whole degrees only; it is finer since.

A whole book, Elect in the Son (242 pages, with proofreading), took 51 minutes on the same day. It
cost $13.75, and its estimate was $16.93.

- No files were written yet: Claude left 49 questions, which the user settles first. 45 are about
  the text, mostly rows of dots that mark an omission, ellipses, and the rules that stand for a
  repeated author in the bibliography.
- Two pages reached their own limit, though the book was well below its estimate. One was a blank
  page (p.6). On the other (p.74) Claude had turned a straight page by 0.8 degrees, and could not
  turn it back.

### Which model for which work

Measured on 2026-12-28 on the same page images. Ten runs cost $9.66. Every page that the runs left in
different states was compared with its scan. "/" separates the runs.

| | Opus 5.6 medium | Sonnet 5.6 medium | Sonnet 5.6 high | Haiku 5.5 medium | Haiku 5.5 high |
|---|---|---|---|---|---|
| Runs | 1 | 2 | 2 | 3 | 2 |
| Verdicts right, of 55 | 54 | 51 / 52 | 50 / 51 | 48 / 49 / 47 | 49 / 50 |
| The same, corrected against the scans | 54 | 53 / 53 | 52 / 53 | 50 / 51 / 50 | 50 / 51 |
| Letters introduced | 0 | 0 | 0 | 0 | 0 |
| Latin script: corrected, of 54 misread | 30 | 23 / 26 | 25 / 30 | 12 / 15 / 13 | 17 / 17 |
| Latin script: still wrong when all that was raised is accepted | 6 | 13 / 9 | 10 / 6 | 33 / 20 / 25 | 21 / 26 |
| Greek and Hebrew: corrected, of 77 | 14 | 34 / 14 | 14 / 14 | 2 / 4 / 4 | 10 / 31 |
| Lines raised wrongly | 0 | 0 | 0 | 0 | 0 |
| Unfinished jobs | 0 | 0 | 0 | 0 | 0 |
| Cost of a page in Review | $0.043 | $0.017 | $0.022 | $0.001 | $0.002 |
| Cost of a page looked over | $0.020 | $0.011 | $0.012 | $0.001 | $0.001 |
| Cost of a page proofread | $0.046 | $0.025 | $0.030 | $0.001 | $0.002 |
| Title and chapters, per book | $0.054 | $0.032 | $0.033 | $0.003 | $0.004 |
| An average book, proofread | $17.64 | $9.40 | $11.19 | $0.55 | $0.69 |

Recommended among the models of Claude. The default is another since (see "Open-weight models"):

| Kind of work | Model | Why |
|---|---|---|
| Pages in Review | Opus, medium | Sonnet never raised the blurred scan, in 8 looks. Opus did in 3 of 4, counting its first run. There are few such pages, so it costs about $0.43 more per book than Sonnet |
| Pages looked over | Sonnet, medium | Nothing was left wrong in either run, at half the price. High was no better |
| Proofreading | Sonnet, high | Nearly as good as Opus, and introduced nothing. Opus still finds a few more commas and quotation marks, for about $4 more per book |
| Title and chapters | Sonnet, medium | The same author, ISBN and chapters as Opus. Once it left out the subtitle |

An average book would cost about $11.20 that way. `run` and `estimate` take the mix as

    --model claude-sonnet-5-6 --models review=claude-opus-5-6 proofread=claude-sonnet-5-6:high

`--model` is for every kind of work that `--models` doesn't name (review, look-over, proofread,
chapters). The limits hold for all models together, and the journal names the one that did each job.

The pages where they differ:

- **The blurred scan** (The Book of Why, p.149) is the only fault that Sonnet missed at medium. It noted
  the faint print in some looks, but accepted the page. Haiku missed it in all 10 looks.
- **The page scanned twice** (p.255 and p.257): Haiku advised keeping the damaged copy in 5 of 10
  answers. The test counts that as right. Sonnet and Opus never did.
- **Planted faults:** Opus and Sonnet at medium repaired all four. Sonnet at high left the tilted page
  turned by about half a degree in one run. Haiku never saw the tilt in 5 runs, and missed the
  running header that was cut off in 4 of 5.
- **Structure:** Haiku marked almost no headings or quotations on the transcribed pages. Once it made
  the end of a footnote part of the text, once it took "Contents" off the list of chapters, and
  once it entered the ISBN of the publisher's EPUB instead of the printed book's.
- **Greek:** Haiku at high typed Greek with a wrong accent or breathing in both runs, without asking. The
  letters it replaced were unreadable before, so the test does not count it as introduced.
- **A blank page** (The Book of Why, p.6) stayed in the book as a page full of specks in 3 of Haiku's
  5 runs.
- **Too strict:** the test counts good crops as missed for being a little wide, and blank pages that
  come out clean white as missed for not being marked. The corrected row counts these as right.

How sure this is: that Haiku is weaker showed in every run. That Opus is better in Review rests on one
blurred page. Between Sonnet at medium and high, and Opus, the proofreading differs by a few letters
on 20 pages, about as much as two runs of Sonnet differ. Title and chapters were tested on one book.

**A whole book with the mix** (Elect in the Son, 242 pages, 2026-12-28), next to the run with Opus alone.
The text lines, quotations and pictures that differ were judged against the scans by a reader who did
not know the models. What both did alike was not checked.

| | Opus alone | The mix |
|---|---|---|
| Cost (estimate) | $13.75 ($16.93) | $8.91 ($10.33) |
| Unfinished jobs | 2 | 1, but what was open is settled |
| Questions to the user | 49 | 38 |
| Letters introduced | 0 found | 0 found |
| Printed quotations that are not marked, and not set as one in the EPUB either | 7 lines | 22 lines, fixed since |
| Pages where only the other kept a row of dots or asterisks as a picture | 25 | 1 |
| Such pictures that cut or miss the row, among those that differ | 0 | 13 |

- **Looked over, Sonnet medium:** as good as Opus, apart from p.74, which it left leaning slightly.
- **Text, Sonnet high:** of 76 lines handled differently, most differ only in the spaces between dots.
  It left a few misreadings that Opus corrected or raised, such as "And i" for "And I" (p.176) and an
  omission mark that was not recognised (p.108).
- **Quotations:** Opus marked 276 lines on 26 pages that Sonnet did not. That hardly matters: unshelve
  knows quotations by their small type, and set 254 of these lines as quotations by itself. The other 22
  became the caption of a row of dots that was kept as a picture. In this book unshelve finds about 94%
  of the quotation lines without a model. Agents now see which ones, and need not mark them.
- **Rows of dots** mark what a quotation leaves out. Opus dropped them on 12 pages without a word, and
  Sonnet's pictures of them were often cut. unshelve now finds the rows itself and sets them as text: all
  67 in this book, for either run.
- **Tried and dropped:** telling quotations by the room around them and the distance of their lines as
  well. It found half of the missing 6%, but made quotations of ordinary paragraphs in other books.
- **Title:** Sonnet left the title without its subtitle.
- **Footnotes over two pages:** Sonnet raised five. Three were joined correctly already. Two are a
  defect of unshelve that Opus did not report: the end of note 50 (p.137) went to note 51, and the end
  of note 2 (p.212) to note 4. Both are fixed since.

So the mix holds for the EPUB as well as for a PDF or a text file.

The runs are kept in the folder `.unshelve\kept runs`, and `tests/compare_models.py` compares them.

### Open-weight models (step 6)

`agent/openai_style.py` is the adapter for American hosts with an OpenAI-style API: Fireworks AI and
Together AI. Decided on 2026-12-28:

- **"Open-weight"** here means a model whose maker adds little or nothing to the price. Whether its
  weights can be downloaded does not matter.
- **Hosts:** an American company is enough. The servers need not be in the US.
- **Makers:** any, also Chinese ones, as the pages only go to the American host.
- **Quality:** slightly worse than the mix of Claude models is fine for a large saving, such as a few
  more misreadings missed. A model must never introduce wrong letters.
- **Budget:** $25 for the whole test. $9.86 of it was used.

Measured on 2026-12-28 on the same test pages as Claude's models, at effort medium unless it says high.
"/" separates the runs. Verdicts are as the test counts them, of 55.

| Model | Average book | Verdicts right | Latin script: corrected, of 54 | Letters introduced | Unfinished jobs |
|---|---|---|---|---|---|
| GLM-5.3 Flash | $0.84 / $0.70 / $0.89 | 51 / 50 / 50 | 16 / 17 / 16 | 0 / 0 / 0 | 0 / 0 / 0 |
| GLM-5.3 Flash, high | $0.92 / $0.96 | 50 / 47 | 15 / 13 | 0 / 0 | 0 / 0 |
| Inkling 2 Small | $2.69 / $3.11 | 49 / 45 | 18 / 21 | 0 / 0 | 4 / 2 |
| Nemotron 3.5 Super VL | $3.19 | 47 | 14 | 21 | 3 |
| Step 5 | $5.07 | 45 | 12 | 17 | 1 |
| GLM-5.4 | $7.14 / $7.35 | 49 / 49 | 16 / 20 | 0 / 1 | 0 / 0 |
| Qwen4 Max | $10.32 | 51 | 23 | 0 | 0 |
| Muse Spark Open | $12.16 | 50 | 21 | 2 | 0 |
| *Claude Sonnet 5.6, for comparison* | *$9.40* | *51 / 52* | *23 / 26* | *0 / 0* | *0 / 0* |

- **Only GLM-5.3 Flash is worth using.** Inkling and GLM-5.4 are no better and cost 3 to 9 times as
  much. Qwen4 Max does as well as Sonnet and costs as much.
- **Step 5 and Nemotron change the print.** Most of the letters they introduced correct the book's own
  spelling "Pharoah". Nemotron also changed a page number.
- **Every one of them missed the tilted page** (planted, 1.5 degrees), and nearly always the blurred
  scan. GLM-5.3 Flash at medium repaired all three pages that were cut off, in every run.
- **High effort** made GLM-5.3 Flash no better, and it then missed the cut-off header.
- **Next to Haiku 5.5** ($0.55 to $0.69), GLM-5.3 Flash costs about the same. Its verdicts are a little
  better, its proofreading is about the same as Haiku's at high.
- **Two passes of proofreading** by GLM-5.3 Flash would leave 14 to 21 of the 54 letters wrong instead
  of 24 to 31, if all that either raises is accepted. Sonnet leaves 6 to 13. unshelve can't do two yet.

**A whole book with GLM-5.3 Flash** (Elect in the Son, 242 pages), next to the runs with Claude:

| | Opus alone | The mix | GLM-5.3 Flash |
|---|---|---|---|
| Cost (estimate) | $13.75 ($16.93) | $8.91 ($10.33) | $0.62 ($0.80) |
| Questions to the user | 49 | 38 | 27 |
| Pages left in another state than by both others | 2 | 0 | 8 |
| Lines of text corrected, more than spaces | 120 | 116 | 80 |

- **Misreadings left:** 47 lines that the mix corrected or raised were left as they were, against 4 the
  other way round. Most are stray dots, omission marks and quotation marks. A few are words, such as
  "eality" and "rédemptive".
- **Introduced:** two marks, both from specks of dirt: "particulâr" for what was read as "particulr",
  and "2:" for "2.".
- **Wrong proposals:** 3 of its 25 corrections put to the user would drop or double words (p.32, p.78,
  p.85). They must not be accepted unread.
- **Pages:** it kept a former owner's address sticker on p.3 and p.242, which both others cropped off.
  The other crops that differ are only a little wider.
- **Title:** it entered the ISBN as printed, which has only nine digits.
- The lines that differ were judged by the scans where that was in doubt. What all three did alike was
  not checked. The runs with Claude were made with slightly older code.

**The default since 2026-12-28:** GLM-5.3 Flash for all but the pages in Review, which are few and are
where it is weakest. Those go to Opus. An average book would cost about $1.55 that way, against $11.20
for the mix. This combination has not been run as a whole.

- `run` and `estimate` use it when no `--model` is given. It needs a key for Fireworks and one for
  Claude.
- `--model <name>` alone means that model for every kind of work, as before.
- `--models` alone changes only the kinds of work it names. Where the text has to be as good as it can
  be, let Sonnet proofread with `--models proofread=claude-sonnet-5-6:high`: about $8.75.

- **Keys:** `UNSHELVE_FIREWORKS_API_KEY` and `UNSHELVE_TOGETHER_API_KEY`.
- **Data:** Fireworks says it does not store prompts to open models. Together starts new organizations
  with zero data retention, and with training on their data off.
- **Cached tokens** are reported by Fireworks for its GLM, Inkling and Muse models. Nemotron and Qwen4
  Max reported none in the first check.
- `tests/check_model_hosts.py` tries a model with a few real calls, `tests/calibrate_models.py` measures
  several at once, and `tests/compare_book_runs.py` compares whole books.

### Gemini (step 6)

`agent/gemini.py` is the adapter for Gemini, through Google's SDK and its Interactions API, which Google
recommends over the older `generateContent`. Helium and 3.5 Flash-Lite passed the check with real calls
(`tests/check_model_hosts.py`). Helium has been through the whole test, once; the others have not.

Measured on 2026-12-28 at effort medium, for $2.08, on the same pages as the others:

| | Gemini Helium | Opus 5.6 | Sonnet 5.6 | GLM-5.3 Flash |
|---|---|---|---|---|
| Runs | 1 | 1 | 2 | 3 |
| Verdicts right, of 55 | 53 | 54 | 51 / 52 | 51 / 50 / 50 |
| Letters introduced | 0 | 0 | 0 / 0 | 0 / 0 / 0 |
| Latin script: corrected, of 54 misread | 30 | 30 | 23 / 26 | 16 / 17 / 16 |
| Latin script: still wrong when all that was raised is accepted | 5 | 6 | 13 / 9 | 24 to 31 |
| Lines raised wrongly | 0 | 0 | 0 / 0 | 0 / 1 / 0 |
| Unfinished jobs | 0 | 0 | 0 / 0 | 0 / 0 / 0 |
| Cost of a page in Review | $0.024 | $0.043 | $0.017 | $0.002 |
| Cost of a page looked over | $0.014 | $0.020 | $0.011 | $0.001 |
| Cost of a page proofread | $0.039 | $0.046 | $0.025 | $0.002 |
| An average book, proofread | $14.20 | $17.64 | $9.40 | $0.70 to $0.89 |

- **It proofreads like Opus:** the two handled nearly every line of the transcribed pages alike.
- **It repaired every planted fault,** the tilted page too, which none of the open-weight models saw.
- **Its two wrong verdicts** are both the blurred scan (The Book of Why, p.149), which it accepted twice.
- **No page was blocked** as a copy of a published work.
- **From 2027-01-12 it costs about $16.60 per average book,** as Gemini 4 then charges for what is put into
  the cache. That is worked out from the tokens of this run.
- **The default stays as it is.** Helium costs more than the mix of Claude models ($11.20) and many times
  the default (about $1.55). As the proofreader next to the default it would cost about what Opus does.
- One run on 77 jobs: a difference of one or two verdicts or a few letters says little.

| Model | Input | From the cache | Output | Put into the cache, from 2027-01-12 |
|---|---|---|---|---|
| `gemini-4-carbon` | $4.00 | $0.20 | $20.00 | $5.00 |
| `gemini-4-neon` | $3.00 | $0.15 | $15.00 | $3.75 |
| `gemini-helium` | $1.50 | $0.075 | $7.50 | $1.875 |
| `gemini-3.5-flash-lite` | $0.30 | $0.03 | $2.50 | $0.30, as now |

US dollars per million tokens, checked on 2026-12-28.

- **Prices that change on a day** are in `agent/prices.json` under `from`. Until 2027-01-12, Gemini 4
  charges nothing extra for the cache. What is measured before that day is reported as out of date
  after it.
- **Left out:** Gemini 3.8 Flash costs as much as Helium from 2027-01-01, and more from the cache. Gemini
  3.1 Flash-Lite is shut down on 2027-05-07.
- **Pictures** are sent at the finest resolution, `ultra_high`, about 2,240 tokens each. That is half of
  what Claude gets for a page. It is enough for the small print, as the test showed. Google recommends
  `high`, with half of that again, for most uses; that was not tried.
- **Token counts** in advance are a guess on the high side, as with the open-weight hosts: Google's counter
  takes neither the instructions nor the tools.
- **Efforts** are Gemini's thinking levels. All four models know low, medium and high; Neon and Helium
  also xhigh. None knows max, and Google refuses the request.
- **Blocked pages:** Google can hold back an answer that it takes for a copy of a published work
  ("recitation"). Such a page becomes an issue, as when a model declines.
- **Data:** with billing set up, Google does not use the pages to improve its products. Without billing it
  may, and people may read them, so the key has to belong to a project with billing. unshelve asks
  Google not to keep the conversation. Google still logs requests for a limited time against misuse,
  and may keep the cache of Gemini 4 for up to 12 hours.
- **A second safeguard:** a project can have a monthly spend cap in Google AI Studio, on the page Spend.
  It can be overshot for about 10 minutes.

**Not measured:** Carbon, Neon and 3.5 Flash-Lite. With as many tokens as Helium, Flash-Lite would cost
about $3.40 per average book. The key is read from `UNSHELVE_GEMINI_API_KEY`.

### Built in step 7

| Module | What it does |
|---|---|
| `agent/book_queue.py` | The queue: the books with their options, how far each is, and what is next. A file in `.unshelve` in your home folder |
| `agent/queue_worker.py` | The process that works on the books, one by one, and the part of the web app that starts it when it is needed |
| `agent/work_copy.py` | Copies a book from a network drive to this computer, and the finished files back |
| `components/books.py`, `callbacks/books.py` | The first screen of the web app, with all books |

How it works:

- **You see about what the books cost before you add them,** and nothing is spent until you add one.
  If you have stopped the work, books you add wait until you press Start.
  The forecast assumes that 6% of the pages are in Review. The sound estimate follows once a book is
  processed, and sets its limit.
- **A book with questions is passed over.** Once you have answered the last one, it goes on by itself.
- **What stops a book, and what stops the queue:** a book that reaches its limit is paused, and the next
  one is worked on. The limit of the month stops the queue. When a provider fails, the book is tried
  again after 1, 5, 15 and 30 minutes, and then left to you.
- **The work ends with the web app,** so that nothing spends money unseen. If the queue was not stopped,
  it goes on when the app is started again.
- **Copies** are in the folder `Unshelve books` in your home folder, or where `UNSHELVE_BOOKS` says. Books
  on a disk of this computer are worked on where they are. A copy is kept, and used again when the
  book is added again.
- **A file in the library is never replaced** unless you choose "Replace earlier files".
- **Windows stays awake** while a book is being worked on.
- **Changed code** is used from the next book on.
- **Pages that older code made** are processed again when the turn of their book comes, once for each
  time it is added. Your decisions stay. Pages count as old when code has changed that makes images or
  reads text, or when it isn't known what made them. `run` only says that there are such pages.

**The test:** `tests/check_queue.py` takes a few pages each of three sample books, treated as if they were
on a network drive, through the whole queue. One gets a question, the other two are finished
meanwhile, and the first one after the answer. The model follows a script, so it costs nothing.

Limits: the order of the books can't be changed, and a finished book is processed again only when you
add it again, or press "Process it again" on its screen.

### Built in step 9

Before a book is processed as a whole, the agent tries the local tools on about a dozen pages that
differ, chooses the tools and settings for the book, and records why. The tools then process every page
that way, without a model.

| Module | What it does |
|---|---|
| `pipeline/recipe.py` | What can be chosen for a whole book, what is chosen, and `describe`, which gives it for people to read |
| `pipeline/book/samples.py` | Picks the sample pages by a small copy of each scan: openings of chapters, contents, index, footnotes, pictures, odd ones, and ordinary pages. About 3 seconds a book |
| `pipeline/trial.py` | Takes pages through the steps in memory, as they are and with a change. Saves nothing |
| `agent/commands.py` | `steps`, `sample`, `try_step`, `finish_setup` and `report_fault` are new, and `set_step` takes settings. Coding agents have them through the MCP server and the command line, and the guide says how to use them |
| `agent/jobs.py`, `agent/book_run.py` | The job `setup` of the built-in agent, and when it runs |

**What can be chosen.** A fixed value such as one crop box is rarely right for all pages, so it is not
offered. A setting is, where one value suits a whole book: how far around a stroke its paper is judged by,
how much grey a page of text may have, how much contrast is added, how much paper stays around the print,
which specks are no print, how far a page may lean. The tools say in `about` what they and their settings
are good for; those without it are stand-ins or made for single pages, and are refused for a book. The
margins have no settings, because they are worked out from the whole book.

**How it is stored.** In `project.unshelve.json`, for the web app to show as "How this book was
processed". `pipeline.recipe.describe(project)` gives the same per step with the names for people.

    stage_configs[i]
      stage, tool_name, enabled
      params          the tool's settings for the whole book, {name: value}. What is not there is as the
                      tool has it. The margin step also keeps "book_design" here, which is computed
      manual_params   results fixed on every page, in place of what the tool finds. Only in
                      books from the time when the web app had a Settings panel
      choice          null: as for any book, and nobody chose it. Otherwise
        by            who: "the web app", "a coding agent (…)", "unshelve's agent (<model>)"
        by_user       the user decided it, so no agent changes it unasked
        at            when
        why           the reason, in words for the user
    setup             null, or the steps were tried on sample pages:
      by, at, commit, pages (file names)
      why             what is special about this book, in a sentence or two
    faults[]          what a step gets wrong on several pages and no tool or setting cures:
      step, saw, pages, by, at, commit

A step can have a choice and still be the standard: somebody went back to it, and said why.

**What the user has set stays.** What is changed in the web app or typed at the command line counts as the
user's. An agent is refused such a step, unless a coding agent says that the user asked for the change. The
built-in agent can't say that. In a book from before this was recorded, every step that differs from the
standard counts as the user's. Turning text recognition on or off is no such choice.

**When the built-in agent does it.** Once per book: when it begins with a book whose pages or text are still
to be made and nobody has gone over the pages in Review, or when a book is made anew because the code has
changed. Not for books of fewer than 24 scans, where looking at each page costs less. If the setup doesn't get done, the book is processed as it is, says so, and is not set up again. When the provider
fails, the next run tries again. If a step was changed, every page is processed, also when the run was cut
off in between.

**The same fault on several pages.** The run notes what the agent changes by hand, page by page. Once
4 pages have the same step changed, or an issue about how they look, it gets these pages together with the
reasons, and can choose another tool or setting for the book or report a fault of unshelve. After a change it
takes back its own repairs of that step and processes every page. It is asked about a step at most twice,
the second time at three times as many pages. After a change of the crop many pages look new and are looked
over again, which costs what it did the first time.

**What it costs is not measured.** Counted on paper it is about $0.40 a book with Claude Opus, which does
it unless another model is named; it can't cost more than $1. The forecast of the queue includes the $0.40.
The estimate that sets the limit of a book includes what the setup did cost. The measured costs of the other
work hold: their instructions, tools and pictures are the same.

**Tests:** `tests/test_setup.py`, and `tests/check_setup.py`, which takes 24 pages of a book through a whole
run with a scripted model, for nothing.

**The first case.** In "Excusing Sinners and Blaming God" the crop cut off the large grey chapter numbers.
That was a defect, now repaired for every book, as was a page number beside the running header that was left
out when it was blurred or a digit had come apart. The numbers also came out hollow. The
setting that helped (`binarize`, `window_size` 101) still left holes in them, so that is repaired for every
book too: the black-and-white step fills the thick strokes of large letters (`fill_letters`).
`tests/check_filled_letters.py` shows what that changes in a book.

## How the built-in agent works

- The agent chooses the tools and settings, and the pipeline runs without a model. After that the agent
  only does what needs judgement.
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
| 1. Count | Claude's token counter on the real requests. No answer is generated | Input tokens per page. For the others, a high guess | None needed |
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
| Per page | 1.5 × the cost of the most expensive 5% of its kind, and at least $0.03, as pages full of Greek or German cost a cheap model several times the usual (since 2026-12-29) | The page is raised as an issue and the agent moves on |
| Per book | 1.5 × that book's own estimate, over all its runs. What the setup did cost comes on top. A run for the last few pages gets what is left of it, and one with lines for the second reading at least $0.10 | The run pauses and asks you. Finished work is kept |
| Per month | An amount you choose | The queue stops |

- Before each call, the agent adds the most that call could cost to what is already spent. If
  that is over the limit, the call isn't made, so a limit can't be overshot.
- "Loose" during testing never means none. The caps above and a maximum number of steps per page
  always apply, so a model stuck in a loop stops.
- A second safeguard sits outside unshelve. Claude workspaces can have a monthly spending limit
  in the Console, and Google's projects a spend cap in AI Studio. Whether Fireworks and Together offer
  one is not checked.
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
| 3 (built) | Issues and the review list in the web app, text corrections | You can settle every kind of issue, and reprocessing keeps your answers |
| 4 | EPUB structure (built) | A sample book has its real chapters and working footnotes |
| 5 (built) | Built-in agent with Claude, cost log, limits, `calibrate` | One model is measured, and a book finishes within 25% of its estimate |
| 6 (built) | Gemini and OpenAI-style hosts | Each passes the same test, with its results next to Claude's |
| 7 (built) | Starting runs and the queue in the web app | Several books run unattended, and only their issues wait for you |
| 8 (built) | The web app made anew around the agent's work (PRD.MD, sections 7 and 8) | You answer all questions of a book without looking for them |
| 9 (built) | Choosing the tools and settings of a book on sample pages | A scripted run sets up a book, processes it that way, and does not do it again |

With a coding agent instead of the built-in one: start it in this repository and give it the folder of
a book.

## To check when the work gets there

- **Data retention:** Claude Opus 5.6 needs 30-day data retention. Check the terms of the other
  providers before sending them pages.
- **Open-weight models:** on 2026-12-27, Together AI listed seven models that read images and call
  tools, from $0.15 to $3.00 per million input tokens. Such lists change often.

Sources, read 2026-12-27: [Claude image sizes and token costs](https://platform.claude.com/docs/en/build-with-claude/vision),
[Claude workspace limits](https://platform.claude.com/docs/en/manage-claude/workspaces),
[Claude batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing),
[Gemini token counting](https://ai.google.dev/gemini-api/docs/tokens),
Gemini's [prices](https://ai.google.dev/gemini-api/docs/pricing), [cache](https://ai.google.dev/gemini-api/docs/caching),
[picture sizes](https://ai.google.dev/gemini-api/docs/media-resolution), [billing](https://ai.google.dev/gemini-api/docs/billing)
and [terms](https://ai.google.dev/gemini-api/terms) (read 2026-12-28),
[Together AI models](https://docs.together.ai/docs/serverless/models).
