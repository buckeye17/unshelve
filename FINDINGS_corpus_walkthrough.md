# Findings: walking nine books through the app

**Date:** 2026-12-22, at commit `d61d750`. Line numbers below are from that commit.

Nine books (2,519 scans) that had never been processed were opened in the web app
and run with default settings. The results were checked with contact sheets, page
samples and the scripts below. The manual controls, saving, reopening and exports
were tried on *Kept for Jesus* and two small test books.

**Status (2026-12-23):** all eleven items are fixed, apart from the leftovers named in their
notes; "Ideas for the leftovers" says which of those are fixed since. Each item starts with a "Fixed" note saying what was checked and what is left; the
text below the note, including its line numbers, describes the app before the fix. All nine
books have been rerun in full with the final code: see "Results after the fixes".

Each numbered item can be taken on its own unless it says otherwise. Each cause is marked:

- **Seen**: observed in the app or its output.
- **Code**: read in the code only. Reproduce it before fixing it.

## Contents

| # | Problem | Priority | Status |
|---|---|---|---|
| 1 | Text at page bottoms is erased as if it were a hand | High: loses content | Fixed |
| 2 | Page numbers outside the text width are deleted | High: loses content | Fixed |
| 3 | Opening a stage's settings turns off the stages below it, including for "Apply all" | High: damages output | Fixed |
| 4 | Manual fixes are lost, or change the whole book | High: damages output | Fixed |
| 5 | Text recognition never runs, so text and EPUB exports are empty | High: missing feature | Fixed |
| 6 | Hands and scanner bed drawn on the page | Medium | Fixed |
| 7 | Covers damaged | Medium | Fixed |
| 8 | The app loses track of processed pages, runs and blanks | Medium | Fixed |
| 9 | Correctly numbered pages flagged as out of order | Medium | Fixed |
| 10 | PDF export settings | Medium | Fixed |
| 11 | Smaller interface issues | Low | Fixed |

## How to test

- **Books:** `Z:\My Documents\Library\<book>`, scans in `jpgs\`. Opening a book
  writes `.unshelve` and `project.unshelve.json` into its folder, so **copy it
  somewhere local first**. Copies are 1 to 3.2 GB each.
- **Page numbers in this file** are the scan's position in the app's page strip,
  starting at 1. They are not the printed number or the number in the filename.
- **Time:** processing took about 1.2 seconds a page in the last run (5 minutes for 250
  pages), and reading the page numbers another 3 to 7 minutes a book, with several jobs
  sharing the machine. Not timed in the app.
  Run one book at a time in the app.
- **Already processed:** *Arminian Theology* and *Calvinism: A Biblical and
  Theological Critique* were left out of this round.

```powershell
# Pages where the hand removal covers print. Works on unprocessed scans, under a minute a book.
.venv\Scripts\python.exe -m tests.check_text_erased "<book>"

# Process whole books without the app, several in a row. Writes .unshelve into each: use copies.
.venv\Scripts\python.exe -m tests.process_books "<book>" "<book>"

# A few pages next to their scans, processed on the fly. Writes nothing into the books.
.venv\Scripts\python.exe -m tests.check_pages out.png "<book>:2,417,425"

# Which pages a change to the stages up to the crop affects, compared with a processed book.
# About a minute for 250 pages. Only reads the books.
.venv\Scripts\python.exe -m tests.compare_crops --sheet out.png "<book>" "<book>"

# Summary, covers, Review list with reasons, order breaks and contact sheets for a processed book.
.venv\Scripts\python.exe -m tests.audit_processed_book "<book>" "<output folder>"
```

In Git Bash, write paths as `C:/...`. A `/c/...` path containing an apostrophe
(*God's Greater Glory*) is not converted and fails.

`pytest tests -q` gave 178 passed before the fixes and 319 after. `check_sparse_print` measures
the limits that tell a nearly empty page from a blank one; rerun it before changing them.

## Results after the fixes

"In Review" is the number of pages the app asks you to look at, for any reason; possible
blanks are among them. "Covered print" is as below.

| Book | Scans | Order confirmed | Processed | In Review | Possible blanks | Covered print |
|---|---|---|---|---|---|---|
| Kept for Jesus | 206 | 192 | 206 | 24 | 15 | 0 |
| Calvinism and Middle Knowledge | 312 | 302 | 312 | 15 | 11 | 0 |
| Calvinism and the Problem of Evil | 322 | 308 | 322 | 12 | 5 | 0 |
| The Book of Why | 432 | 417 | 432 | 21 | 3 | 0 |
| Elect in the Son | 242 | 233 | 242 | 22 | 9 | 0 |
| God's Greater Glory | 253 | 235 | 253 | 22 | 8 | 0 |
| Liberating Romans | 250 | 235 | 250 | 13 | 2 | 0 |
| Justification of God | 246 | 238 | 246 | 12 | 7 | 0 |
| Excusing Sinners and Blaming God | 256 | 238 | 256 | 18 | 6 | 0 |

These books were run with `process_books`, which uses the app's own pipeline; "Processed" is
the number of finished pages on disk. The app itself was tried on a small book
(item 8). All nine were run again after fixes A to C under "Ideas for the leftovers", with text
recognition: the counts are the same, and no page failed.

## Results before the fixes

"Covered print" is the number of pages where `check_text_erased` finds 10 or more
letter-like marks under the hand mask. It is a list of pages to look at, not a count
of damaged pages: only *Excusing Sinners* is confirmed to lose body text.

| Book | Scans | Order confirmed | Shown as processed | Hand or bed drawn in | Covered print |
|---|---|---|---|---|---|
| Kept for Jesus | 206 | 191 | 64 | about 19 | 39 |
| Calvinism and Middle Knowledge | 312 | 45 | 89 | about 13 | 65 |
| Calvinism and the Problem of Evil | 322 | 65 | 111 | 3 | 95 |
| The Book of Why | 432 | 416 | 215 | about 16 | 19 |
| Elect in the Son | 242 | 228 | 88 | 0 | 7 |
| God's Greater Glory | 253 | 215 | 110 | 11 | 4 |
| Liberating Romans | 250 | 209 | 67 | 0 | 1 |
| Justification of God | 246 | 223 | 85 | 1 or 2 | 3 |
| Excusing Sinners and Blaming God | 256 | 16 | 95 | 0 | 60 |

---

## 1. Text at page bottoms is erased as if it were a hand

> **Fixed.** Warm areas now need a strongly skin-coloured core, and a region at the scan
> edge that carries rows of print is kept. If print would still be covered, crop confidence
> drops and the page shows in Review as "check crop".
>
> **Checked:** `check_text_erased` finds 0 of 256 pages in *Excusing Sinners* (was 60). The
> ten pages below keep all their text, and the five pages with real hands are still clean.
> `check_text_erased` now uses the crop's own mask, so its counts can't be compared with
> the old "Covered print" column. All nine books now give 0.

**Seen.** In *Excusing Sinners*, words and whole lines at the bottom of pages are
painted over. 60 of 256 pages have 10 or more covered marks. Ten pages at the low end
(6, 24, 32, 78, 122, 124, 128, 140, 152, 162) were compared with their scans, and all
ten had lost text:

- 6: the last line
- 24: the start of footnote 22
- 32: footnote 16
- 78: footnote 17

Heavily affected pages include 38, 50, 64, 68 and 108. Nothing warns the user: the
damaged pages checked scored 0.97 to 0.999 crop confidence.

**Cause.** `_foreign_border_mask`
([tight_text_crop.py:163](pipeline/stages/crop/tight_text_crop.py:163)) treats anything
warmer than the paper by `_FOREIGN_WARM_DELTA` (30) and connected to the scan edge as a
hand. These pages have a pinkish tint along the bottom, so the paper itself matches and
the mask runs up into the text. The text is then dropped from the ink (line 368) and
painted out by `_paint_foreign` (line 545).

The comment above `_FOREIGN_DARK_DELTA` says print is never connected to the border.
That fails once the paper between them counts as foreign.

**Leads, not tried:**
- Compare warmth with the local paper colour instead of one value for the page.
- Require skin-like brightness or texture as well as warmth.
- Refuse to remove a region that contains many letter-like marks, and flag the page.
  The counting in `tests/check_text_erased.py` could be reused.

**Done when:**
- The ten pages above keep all their text.
- Real hands are still removed on pages that work today: *Middle Knowledge* 106,
  *Problem of Evil* 22, *Kept for Jesus* 64, *The Book of Why* 60 and
  *Elect in the Son* 153. Their body text was intact.
- If removal still covers print, the page's confidence drops or it appears in Review.

**Not checked:** *God's Greater Glory*, *Liberating Romans* and *Justification of God*
were not sampled for this. Their counts are low (4, 1 and 3).

## 2. Page numbers outside the text width are deleted

> **Fixed.** Small print level with the first or last line is kept. The margin stage
> centres the text column without the number, so pages stay aligned.
>
> **Checked:** every page named below keeps its number and header. On scans 100 to 139,
> order was confirmed for 40 of 40 pages in each of *Excusing Sinners*, *Middle Knowledge*
> and *Problem of Evil*, with no off-size pages. The full runs since then agree (see the table).

**Seen.** Sampled pages that lost their printed number:

| Book | Lost | Pages |
|---|---|---|
| Problem of Evil | 5 of 6 | includes 22 |
| Middle Knowledge | 5 of 6 | includes 20, 22 (also lost the running header), 106 |
| Excusing Sinners | 5 of 5 text pages | 30, 70, 111, 151, 200 |
| The Book of Why | 1 of 6 | 24 |
| Elect in the Son | 0 of 6 | |

This is the likely reason order is confirmed for so few pages in the first three books:
the number check reads the cropped image.

**Cause.** [tight_text_crop.py:462](pipeline/stages/crop/tight_text_crop.py:462) drops
every blob wholly outside the text column ("Ignored N blob(s) beside the text column").
The `_COLUMN_*` comment assumes page numbers always sit within the column. In these books
they are printed in the outer margin.

The rule also removes real hands and edge marks, and in some books that is most of what
it does. The audit's "dropped marks beside the text" count therefore does **not** count
lost page numbers.

**Lead, not tried:** keep a small, dark, digit-sized blob level with the first or last
text line or header, especially when it recurs at the same place on other pages.

**Done when:** the pages above keep their numbers and headers, order is confirmed on most
pages of the three books, and hands beside the text are still removed.

**Watch for:** keeping the number widens the crop box, and the margin stage builds the
book's page layout from that box. Check that margins stay consistent
(`tests/check_margin_consistency.py`).

## 3. Opening a stage's settings turns off the stages below it

> **Fixed.** The preview limit is kept apart from the on/off switches, and a "Preview:
> after ..." badge shows when it applies. **Checked** in the app on a 10-page book.

**Seen.** Expanding a section in the pipeline panel disables every stage below it.
"Apply all" pressed with a section open ran the whole book with only three stages. The
page strip kept showing the old, clean thumbnails, so nothing looked wrong.

**Cause.** This is deliberate for previews: `_expansion_update`
([pipeline_callbacks.py:104](callbacks/pipeline_callbacks.py:104)) turns the later stages
off so the preview stops at the open stage, and restores them on collapse. But it writes
to the project's real `enabled` flags, which "Apply all", manual edits and Save also use.

The thumbnail address only changes when the page's stored values change
([page_strip_callbacks.py:159](callbacks/page_strip_callbacks.py:159)), and stages that
didn't run keep their old stored values. That probably explains the stale thumbnails.

**Lead:** keep the preview limit in its own state and leave `enabled` to the user's
own on/off switch.

**Done when:** "Apply all", manual edits, Save and export give the same result whether a
section is open or closed, and thumbnails always match the processed image.

## 4. Manual fixes are lost, or change the whole book

> **Fixed.** The tool choice in the panel is now "Tool (this page)", and a page's own tool
> and values are used whenever it is processed. Manual Crop starts from the automatic box,
> "Reset page" reprocesses the page, and step-through writes the finished page only after
> its last stage.
>
> **Checked** in the app on a 10-page book: a manual crop survived "Apply all" with the
> section open, save, reload and reopen, and changed no other page.

Do this after item 3, which causes part of it.

**Seen:**
- After a manual crop or straighten, the page skips the later stages and exports that way.
- "Apply all" erased a manual straighten.
- Choosing Manual Crop for one page sets the crop tool for the whole book, so a later
  "Apply all" uses it everywhere.
- Choosing Manual Crop discards the automatic box instead of starting from it.
- "Reset page" only clears labels. The processed image stays the same.
- Step-through ignores manual values and doesn't refresh the thumbnail.

**Cause:**
- `reapply_page_with_override`
  ([runner.py:112](pipeline/runner.py:112)) skips disabled stages, then saves the partial
  result as the page's final image. The section being edited is open, so the later stages
  are off (item 3).
- `process_page` ([runner.py:40](pipeline/runner.py:40)) only receives the book's
  settings. It never sees a page's own manual values.
- `cb_update_stage_tool`
  ([pipeline_callbacks.py:194](callbacks/pipeline_callbacks.py:194)) writes the tool to the
  book's `stage_configs`. There is no per-page tool choice.
- `cb_reset_page` ([page_callbacks.py:65](callbacks/page_callbacks.py:65)) empties the
  stored values and runs nothing.
- **Code:** each step of step-through overwrites the page's final image (end of
  `cb_step_through_advance`), so stopping partway would leave an unfinished page to export.

**Done when:** a manual crop on one page gets every later stage, survives "Apply all",
save and reopen, and changes no other page. "Reset page" returns it to the automatic result.

## 5. Text recognition never runs

> **Fixed.** With the OCR stage on, a run ends by reading every finished page in the
> page-number process and saving the text next to the page image. Replacing a page's image
> deletes its text. An export first reads any page that has none, so switching OCR on for a
> finished book needs no new run. The PDF text is invisible (fpdf2 2.8.7 can do that) and
> sits on each printed word. Exports with missing text name the pages in a warning; text and
> EPUB files with no text at all are not written.
>
> OCR is still off by default. Its default tool is now PP-OCRv6 (PaddleOCR's models, run by
> RapidOCR), which replaced EasyOCR after a comparison on 11 transcribed pages, one from each
> book (`tests/compare_ocr.py`): 0.41% of characters wrong instead of 3.01%, and 0.7 seconds
> a page instead of 3.1. docTR came second with 1.07%. PP-OCRv6's word boxes are up to half a
> letter off, so `word_boxes.py` moves them to the white gaps between the words. Of 737
> five-word phrases, 698 can be found in the exported PDF, against 409 with EasyOCR
> (`tests/check_pdf_search.py`). Tesseract isn't installed; choosing it gives an error saying
> so. Page numbers and blank pages still use EasyOCR.
>
> `word_fixes.py` then puts back spaces lost in tight print ("ofJesus", "W.Torrance") and
> turns "LoRD" into "LORD". On 22 transcribed pages this took lost spaces from 31 to 14 (most
> of the rest stand beside a dropped footnote number) and wrong words from 1.67% to 1.28%.
> Nearly all the gain is on two tightly set books; on the 11 pages the rules were not
> written for, one space came back. On all 142 sample scans the rules change 37 of 46,881
> words, none of them wrongly as far as could be seen.
>
> `footnote_marks.py` finds the small raised footnote numbers, reads each one enlarged and
> takes it off the page before the lines are read. On the 22 pages this took wrong characters
> from 0.35% to 0.23%, wrong words from 1.28% to 0.92%, and phrases found in the PDF from
> 1467 to 1495 of 1535, for 0.12 seconds more per page. On 113 other pages it took 160
> numbers, all real ones: 157 whole, and three without their first digit, which was then read
> with the line. Pages read before this keep their old text until they are processed again.
>
> **Checked** in the app on 12 pages of *Kept for Jesus*: all three exports held the book's
> text, phrases could be found in the PDF, two-column index pages read in order, and a reset
> page was read again. That was with EasyOCR.
>
> **Left:**
> - PP-OCRv6 reads Greek badly, now the most common mistake.
> - Footnote numbers whose digits touch each other or the next word are still read with
>   their line, and often lost.
> - Tesseract and Docling have not been run for real: Tesseract isn't installed, and
>   Docling would first have to download its models.
> - Greek, Chinese, Japanese and Korean text can't go in the PDF text layer; the export says so.

**Seen.** Text and EPUB exports report success but hold only "no OCR data" placeholders,
even with OCR switched on and "Apply all" run. PDFs have no searchable text.

**Cause.** The three tools in `pipeline/stages/ocr/` each define `run_ocr`, but nothing
calls it. Nothing calls `save_ocr` ([cache.py:122](store/cache.py:122)) either, and the
exporters read from that empty cache.

**To know before starting:**
- EasyOCR already works here on the GPU for page numbers. No Tesseract install was found.
- `_verify_page_numbers` in `runner.py` shows how to run OCR in its own process. Its
  comments explain why it must stay out of the web server's process.
- **Code:** the PDF text layer is white 6-point text drawn on top of the image, so it could
  mark dark pages and won't line up with the words
  ([pdf_exporter.py:142](exporters/pdf_exporter.py:142)). Its comment says fpdf2 can't write
  invisible text; check that against the installed version.
- Fix items 1 and 2 before running it on whole books, or it will read damaged pages.

**Done when:** all three exports contain the book's real text, and exporting without OCR
data warns instead of reporting success.

## 6. Hands and scanner bed drawn on the page

> **Fixed**, except for the pages under "Left". When bed and hand covered much of the scan,
> it no longer passed for a paper page and hand removal was skipped; it is now judged on what
> is left. Fingertips that don't reach the scan's border are removed as well. In scans without
> colour (*The Book of Why*) the hand lies beyond the page's edge, a dark line down the whole
> scan with print on one side only, and everything beyond that line is dropped.
>
> Pages whose size differs from the rest of the book by more than 3% now show in Review as
> "unusual size".
>
> **Checked:** all nine books in full; every page listed below was looked at.
>
> **Later fixed:** the strip of the page's edge on *Elect in the Son* 233, the dark strip along
> the bottom of *Liberating Romans* 205, 229 and 231, and the finger specks on 205 and 229.
>
> **Left:**
> - *The Book of Why* 6, an empty page, keeps part of a thumb, and back cover 432 a few specks
>   beside the text. Both show in Review, though only for their missing page number.
> - *Liberating Romans* 116, 118, 122, 130, 160 and 174 keep a finger speck in the margin. No
>   text is touched, and they are **not** in Review.
>
> See "Ideas for the leftovers".

**Seen.** The hand or scanner bed stays in as dark outlines, usually with the page at the
wrong size. Crop confidence is mostly high, so few are flagged for it.

| Book | Pages |
|---|---|
| Kept for Jesus | 4, 8, 10, 12, 16, 20, 22, 24, 26, 30, 32, 34, 36, 42, 173, 175, 183, 189, 205 |
| Middle Knowledge | about 13 between 263 and 309 |
| Problem of Evil | 283, 291, 295 |
| The Book of Why | 2, 14 pages between 393 and 429, back cover 432 |
| God's Greater Glory | 195, 197, 199, 201, 217, 233, 243, 245, 247, 249, 251 |
| Justification of God | 233; blank page 10 is cropped to the hand on a pink background |

Smaller edge marks remain on *God's Greater Glory* 60, 64, 66, 74, 76, 82;
*Liberating Romans* 114, 167, 171; *Elect in the Son* 233; *Justification of God* 38, 54.

*The Book of Why* is a special case. Its scans are already harsh black and white, so hands
have no colour to detect, and enhancement strengthens the speckle (page 143).

**Cause:** not established.

**Lead:** a page whose crop or final size is far from the book's median is easy to detect.
The audit's "off-size pages" already lists them. Sending those to Review would help even
before the crop improves.

**Done when:** the listed pages are clean or appear in Review. Recheck after item 1, since
both involve the hand mask.

## 7. Covers damaged

> **Fixed.** The first and last scan are treated as a cover when they look like one: dark, or
> with colour on at least 3% of the scan. A cover is only straightened and scaled. It keeps
> its colour, is not cleaned, and takes no part in the page numbering.
>
> If the guess is wrong, choose another tool under Crop for that page. For a cover elsewhere
> in the book, choose "Cover (keep whole, in colour)".
>
> **Checked:** first and last scans of all eleven books in the library, side by side with the
> results (`check_pages`). All covers listed below keep their colour and printing, and
> ordinary first and last pages are still cleaned.
>
> **Left:** *The Book of Why* has no colour, so its covers are handled as pages. All print
> is kept.

**Seen:**
- *Kept for Jesus*: author's name, and the back cover's text, logo and barcode
- *Middle Knowledge*, *Liberating Romans*, *Excusing Sinners*: back cover
- *Problem of Evil*: "Calvinism" missing from the front, top of the back missing
- *God's Greater Glory*: top of the back missing
- *Justification of God*: front turned black and white and lost the "J" of JOHN PIPER
- *The Book of Why*: hand left on the back cover

**Cause:** not traced for each cover. The crop's design-page guard (`_DESIGN_*` in
`tight_text_crop.py`) exists for covers but doesn't catch these.

**Lead:** detect covers, or let the user mark them, and only straighten and trim them to
the paper.

**Done when:** covers keep their colour and all their printing.

## 8. The app loses track of processed pages, runs and blanks

> **Fixed.** The browser now tells the server how many page results it has, and gets the rest,
> so a lost response costs nothing. The server remembers the open book: a refresh returns to
> it, to the same page and to a run in progress. Reopening restores blank flags, joins a run
> that is already going, and is refused while another book is processing.
>
> Two causes of "the server did not respond" are gone. The browser no longer uploads the whole
> book twice a second during a run, and page processing runs below normal priority.
>
> **Also found and fixed:** clicking elsewhere while a change to one page was being applied
> could drop the change from the open book, although the page image already showed it, and
> "Apply all" then lost it. Clicks are now blocked until the change is in ("Applying to this
> page…"). A page that was never processed, for example a damaged scan, had a green dot; it now
> shows in Review as "not processed", and a page where a step broke off as "<step> failed".
>
> **Checked** in the app on a book of 26 scans, one of them damaged: refresh during and after
> a run, stopping, reopening, and changing a page's tool while clicking elsewhere.

**Seen:**
- The "processed" count was wrong for every book (table above), although every page was on
  disk. After saving *Kept for Jesus*, the project file held values for only 64 of 206 pages.
- Refreshing during a run gives an empty app. After reopening, the pages looked finished
  with no blank or page-order flags.
- "Callback failed: the server did not respond" appeared four times, three of them during
  *The Book of Why*.

**Cause:**
- `poll_pipeline` ([runtime.py:202](runtime.py:202)) hands each page's result over once and
  forgets it, so a lost response loses those pages. The comment just below explains why the
  other results are repeated until applied; page results need the same.
- `cb_init_app` ([project_callbacks.py:28](callbacks/project_callbacks.py:28)) always starts
  empty, and all browser state is held in memory only.
- Reopening restores stage values and page numbers from the cache, but **not** blank
  detection. Page-order flags do come back if the number check had finished before
  reopening; during a run it hasn't.
- **Code:** reopening during a run may start a second run over the remaining pages, because
  `cb_load_project` doesn't check for one already going.

**Done when:** the count matches the pages on disk after every run, a refresh returns to the
open book and any run in progress, and reopening restores blank flags.

## 9. Correctly numbered pages flagged as out of order

> **Fixed.** When the two nearest numbers disagree with a page, the twelve nearest on that side
> vote. Numbers that lost their first digit are restored when the pages around agree on the
> full number, and single misreads inside a run that is otherwise complete are bridged. A page
> scanned twice is named as "duplicate scan" on both copies.
>
> **Checked** on all nine books: order is confirmed on 2,398 of 2,519 scans, up from 1,608. All
> the correct pages listed below are confirmed, and *The Book of Why* 254 to 257 are reported as
> duplicates. What is left in Review is mostly front matter without printed numbers.
>
> **Later fixed:** *Middle Knowledge* 35, 36 and 302, correct pages flagged because of footnote
> numbers near them. See "Ideas for the leftovers", B.
>
> *Middle Knowledge* 27 and 305, confirmed with the number of a footnote (45 and 12) instead of
> their own (xxvii and 271). See "Footnote numbers taken for page numbers" under B.

**Seen.** Flagged pages whose number was read correctly:

| Book | Flagged | Correct |
|---|---|---|
| Liberating Romans | 24 | 15, 121, 132, 181, 185, 187, 190, 193 |
| God's Greater Glory | 13 | 18, 187, 196, 246, 251 |
| Elect in the Son | 3 | 240 |

The misreads around them are mostly footnote or index numbers, or a lost first digit
(*Liberating Romans* 182 reads 70 instead of 170).

**Cause.** `_side_ok` ([page_numbers.py:178](pipeline/book/page_numbers.py:178)) compares a
page with only the two nearest numbers on each side. Two misread neighbours are enough to
fail a correct page.

**Lead:** fit the sequence over a wider window, so a long run of agreeing pages outvotes a
few misreads.

**Must keep working:** the check found a real mistake. In *The Book of Why*, scans 256 and
257 repeat 254 and 255 (printed pages 244 and 245), and it flags 255 and 256. The app should
say "duplicate scan" here. Scan 257 shows more of the text cut off at the right edge of 255,
so it may be the better copy to keep.

**Done when:** the correct pages above are confirmed and the duplicate is still reported.
The audit script prints the flagged pages with every number read on them. Recheck after
item 2, which gives the check many more numbers.

## 10. PDF export settings

> **Fixed.** A margin of 0 is respected, "Custom" has width and height fields, and impossible
> sizes or margins give a message. The new default size is "Same as the book": the page at 300
> DPI, with any extra margins added around it. **The default margins are now 0 instead of
> 10 mm**, because processed pages already have margins.
>
> Pages that can't be read are named in a warning. A missing one used to be left out silently,
> and a damaged one stopped the export.
>
> **Checked:** every size and the margins in tests, and a 120 × 180 mm export from the app.
>
> **Later: smaller files.** Pages that are pure black and white, about 95% of a book, are now
> stored at one bit per pixel. That is exact, unlike JPEG, and *Arminian Theology* went from
> 308 to 56 MB, *Calvinism: A Biblical and Theological Critique* from 657 to 41 MB. Pages with
> colour or grey, such as highlighting and covers, are JPEGs as before; the quality setting
> applies only to them.

PDF export itself worked: 206 pages in 22 seconds, 201.6 MB.

**Code**, not run:
- A margin of 0 becomes 10 mm, from `float(mt or 10)`
  ([export_callbacks.py:68](callbacks/export_callbacks.py:68)).
- "Custom" page size has no width or height fields, so it gives A4
  ([pdf_exporter.py:20](exporters/pdf_exporter.py:20)).
- The exporter also has a "Detected" size that returns A4, but the app doesn't offer it.
  Matching the book's own page size may be the more useful default.

**Done when:** a margin of 0 is respected and every size offered gives that size.

## 11. Smaller interface issues

> **Fixed**, all of them:
> - The developer toolbar is off. Set `UNSHELVE_DEBUG=1` to get it back.
> - "Saved." is a notice that goes away. Notices no longer cover Prev and Next.
> - Enter submits the Open dialog, paths may be in quotes, and mistakes are explained in the
>   dialog, which stays open.
> - With the Review filter on, Prev and Next go through the pages needing review. "Mark
>   reviewed" takes a page off the list until it gets a new reason.
> - The Export window is readable throughout.
> - A run shows the time left in the current step and has a Stop button. Finished pages are
>   kept.
> - Blank pages come out white.
>
> **The "header-only" pages were a bigger problem than a grey background.** *Problem of Evil*
> 318, *Excusing Sinners* 197 and *Liberating Romans* 171 hold a few lines of text, and all but
> the header was being erased because the crop took them for blank. A page with rows of
> letters is no longer blank to the crop; where the crop and the blank check disagree, the page
> shows in Review as "check crop".
>
> **Checked** in the app.

All **Seen**:

- The Dash developer toolbar covers buttons at the bottom. `DEBUG = True` is fixed in
  [config.py](config.py).
- "✓ Saved" never clears and shifts the toolbar.
- Enter doesn't submit the Open dialog. Paths in quotes, as Windows' "Copy as path" gives
  them, are rejected, and the dialog closes.
- The error message is cut off.
- With the Review filter on, Next goes to the next page of the book, not the next one
  needing review.
- Pages can't be marked as reviewed.
- The previous book's page-order notice still shows when the next book opens.
- Some text in the Export window is dark on dark.
- No cancel button or time estimate was seen during a run.
- Nearly empty pages stay as grey photos instead of clean white: detected blanks before
  they are accepted, and header-only pages such as *Problem of Evil* 318 and
  *Excusing Sinners* 197.

## Ideas for the leftovers

A to C are in the app; D to F are not. **Tried** means a throwaway copy of the code was run
on the pages named; **Idea** means it wasn't. The causes were measured on the pages
themselves. The order is the suggested order of work.

| | Leftover | Pages | Status |
|---|---|---|---|
| A | Dark strip along the bottom | *Liberating Romans* 205, 229, 231 | Fixed |
| B | Correct pages flagged as out of order | *Middle Knowledge* 35, 36, 302 | Fixed |
| C | Strip of the page's edge | *Elect in the Son* 233 | Fixed |
| D | Finger specks in the margin | *Liberating Romans* 116, 118, 122, 130, 160, 174 | Finding them tried, needs a guard |
| E | Marks that Review doesn't mention | D, and whatever else slips through | Idea |
| F | Thumbs in scans without colour | *The Book of Why* 6, 432 | Idea, low value |

### A. Dark strip along the bottom

> **Fixed** in `rotate_expanded` (`pipeline/stages/deskew/__init__.py`), which all deskew tools
> now share.

**Cause:** the crop removes dark areas that touch the edge of the scan, and in the raw scan
this strip does. But the last one or two pixel rows of these scans are pure white. Deskew
fills the corners it opens up by repeating the outermost pixels, so it repeated white, and the
strip ended up 27 to 56 pixels away from the edge.

**Now:** the outer 4 pixels are overwritten with their inner neighbours before rotating.

**Checked** together with C by cropping all nine books again (`compare_crops`): 2,495 of 2,519
crops are the same to the pixel. Those that changed noticeably:

| Pages | Change |
|---|---|
| *Liberating Romans* 205, 229, 231 | Strip gone, finger specks on 205 and 229 too, all text kept |
| *Elect in the Son* 233 | Cropped to its two words (C) |
| *The Book of Why* 397 | A scrap of the page's edge gone |
| *Elect in the Son* 89, *The Book of Why* 5 | Same crop, higher confidence |
| *Kept for Jesus* 12, 120, *Problem of Evil* 10 | Blank pages, about 15 pixels taller |

**Also changed:** *Elect in the Son* 32 would have shown in Review for no reason, because deskew
smears the scan's last row into streaks that pass for letters. Marks that touch the edge no
longer count as print there (`_off_the_border` in `tight_text_crop.py`). No other page is
affected.

### B. Correct pages flagged as out of order

> **Fixed** in `_side_ok` (`page_numbers.py`).

**Cause:** three footnote numbers in a row (11, 12, 13 on scans 304 to 306) outvoted the two
real page numbers behind them. Before scan 35, two footnote numbers (45, 46) did the same.

**Now:** a competing count votes only if at least 5 pages in the whole book share it, or if it
is within 12 of the page's own count. A page whose own count is shared by at least 20 pages
needs only 2 supporters on a side.

The second half of the first rule was not in the trial. Without it, a missing scan close to the
end of a book would have been reported on one of its two neighbours only, because few pages
share the new count there. A missing or repeated scan moves the count by a page or two;
footnote numbers are usually far off.

**Checked** on the saved numbers of all nine books: 35, 36 and 302 become confirmed, 35 with its
right number (1, not 2), and no other page changes. *The Book of Why* 254 to 257 are still
reported. New tests cover a missing and a repeated scan close to the end of a book.

#### Footnote numbers taken for page numbers

> **Fixed** in `_without_stray_numbers` (`page_numbers.py`).

**Cause:** on scans 304 to 306 (printed pages 270 to 272) the page number is clipped off the
scan, and the only numbers read are those of footnotes 11, 12 and 13. They count up like pages,
so 305 was confirmed as page 12 without being flagged. Scan 27 (xxvii) was confirmed as page 45
in the same way.

**Now:** the app learns where a book prints its page numbers. If at least 80% of the numbers that
follow the book's count are at the top, a number from the bottom is ignored, and the other way
round. In these nine books the share is 94% or more. Numbers within 12 of the book's count are
kept wherever they are, so chapter openings with their number at the bottom still count, and so
does a page next to a missing scan. Arabic and roman numbers are handled separately.

**Checked** on the saved numbers of all nine books. *Middle Knowledge* 27, 28 and 303 to 307 now
have their right numbers, worked out from the pages around them, and the book has 15 pages in
Review instead of 20. No other book gains or loses a confirmed page. Some front matter and index
pages there are flagged as "order unconfirmed" instead of "breaks page order" or the reverse. With
one scan taken out or repeated, 1,626 times in all, exactly the same cases are reported as before.

**Not covered:** in a book with its page numbers at the bottom, such as *Liberating Romans*,
footnote numbers are in the usual place too.

### C. Strip of the page's edge

> **Fixed:** `_BED_MIN_AREA_FRAC` in `tight_text_crop.py` is 0.10 (was 0.15).

**Cause:** the dark bed was found, but the guard for designed pages (`_DESIGN_*`) then stopped
its removal. The page has two words on it, so the bed is 59% of all its ink. A bed is exempt
from the guard from a certain share of the scan; this one covers 10.5%.

**Checked** as under A, and on the first and last scan of all nine books: the covers, which the
guard was made for, keep their colour and printing. Page 233 still shows in Review ("check
crop"), as nearly empty pages do.

### D. Finger specks in the margin

**Cause:** `_fingertips` only accepts a patch within 5% of the scan's width from the side.
These sit 8 to 14% in, or up to 45% where half of the scan is empty. It also requires the
patch to be clear of the text column of the whole page, which fails when the page is tilted
or has a wide footnote line.

**Fix:** drop the distance limit, compare the patch with the text on its own rows only, and
lower the smallest size a little (0.0003 to 0.00025 of the scan).

**Tried** on 237 pages of six books, only to see which patches it finds. In *Liberating
Romans* it found 24 patches, all real fingertips, including every page listed. The one false
hit was *God's Greater Glory* 99: yellow highlighting after a short last line. So it needs a
guard, for example that no more than about half of the patch lies inside the page's text
column.

**Check:** highlighted pages first (*Justification of God* 20 to 70, *God's Greater Glory* 23,
52, 54, 77, 99, 134, 151, *Kept for Jesus* 137, 143, 164).

### E. Marks that Review doesn't mention

The specks matter mainly because nobody is told about them. Two ideas that don't depend on
finding every cause:

- **Say so in Review.** After processing, look for marks outside the text column that are
  larger than a letter and not level with a line of print (page numbers and side notes are),
  and add the reason "mark in the margin". Count the hits on the nine books first; if there
  are more than a few per book, the limit is too low.
- **An eraser.** A box drawn on the page that is painted white, stored with the page's own
  settings like a manual crop, so that "Apply all" keeps it. This would deal with anything the
  automatic steps miss, F included.

### F. Thumbs in scans without colour

**Cause, page 6:** `_beyond_page_edge` misses it on every count. The scan is too narrow (0.80
of its height, 0.95 needed), the edge line lies too far left (21%, 25 to 75% allowed) and
shows in 79% of the rows (85% needed), and an empty page has no print to tell which side is
the page.

**Cause, page 432:** the line is found and everything beyond it removed, but the thumb reaches
over the edge onto the page.

**Fix:** for 432, also remove dark pieces that hang together with the removed line and carry
no letters. For 6, don't loosen the limits for one empty page: marking it with the **Blank**
button already exports it clean.

## What works and should stay that way

- Normal text pages come out clean and evenly sized.
- Detected blanks looked right in every book.
- Yellow highlighting survives.
- No processing errors in the seven books audited for them.
