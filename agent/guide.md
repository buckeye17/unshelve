# Taking a book from scans to finished files

A book is a folder of page scans, in the folder itself or in a `jpgs` subfolder. unshelve
straightens, crops and cleans every page without help. Your part is what needs judgement: the
pages it puts in Review, and faults it didn't notice.

Work on a local copy. If the book is on a network drive or in a library, copy its folder to a
local one first (at least the scans, and `project.unshelve.json` if there is one, which holds the
user's earlier decisions). Tell the user where the finished files are; copy them back only if they
asked for that.

The names below are those of the MCP tools. On the command line they are written with a dash, what
a tool can't do without comes first, and the rest are options:

    unshelve set-step "C:\Books\My Book" ocr --enabled --why "The PDF should be searchable"
    unshelve sample "C:\Books\My Book" --pages 9,63
    unshelve try-step "C:\Books\My Book" 9,63,87 binarize --settings window_size=101
    unshelve set-step "C:\Books\My Book" binarize --settings window_size=101 --why "..."
    unshelve finish-setup "C:\Books\My Book" 9,63,87 --why "..."
    unshelve look "C:\Books\My Book" 12 --view before_crop --region 0,0,900,700
    unshelve change-step "C:\Books\My Book" 12 crop --values crop_box=197,590,1530,1884 --why "..."
    unshelve change-step "C:\Books\My Book" 12 crop --automatic --why "..."
    unshelve mark-blank "C:\Books\My Book" 6,10 --why "Only show-through"
    unshelve read-text "C:\Books\My Book" 12-15 --lines
    unshelve correct-text "C:\Books\My Book" 12 "tbe elect" "the elect" --why "The print has an h"
    unshelve raise-issue "C:\Books\My Book" 45 "missing scan" --saw "..." --recommends "..."
    unshelve set-details "C:\Books\My Book" --title "My Book" --author "A. Writer" --why "..."
    unshelve set-outline "C:\Books\My Book" --chapters "9: Preface" "13: 1. Beginnings" --why "..."
    unshelve set-lines "C:\Books\My Book" 12 3,7-9 quote --why "..."
    unshelve set-pictures "C:\Books\My Book" 40 --regions 200,300,1900,1400 --why "A table"
    unshelve export "C:\Books\My Book" epub

`unshelve <command> --help` has the details of each.

## Order of work

1. `status`: what is done, what is waiting. If issues are left to you, do those first: the user
   has answered them. Then `close_issue`.
2. `set_step`: turn the step `ocr` on, unless the user wants a PDF without text. If `status` says that
   the book is not set up, do that before you process it: see below.
3. `process`. A book of 280 pages takes some minutes. If it stops halfway, process again: finished
   pages are kept.
4. Go through the pages in Review, using `page_info` and `look`. Fix each one, accept it or raise an issue.
5. Look over the whole book with `sheet`, 12 pages at a time, for faults nobody flagged: a cut-off
   line, a missing page number, a tilted page, a finger or part of the next page, a page that is
   too dark or washed out. If the same thing is wrong on several pages, don't put each one right:
   find the tool or setting that cures it for the book, as when setting it up, and process every page
   again. Use `look` where something seems wrong. Print that lies wholly outside
   the crop is not flagged: on pages with an unusual layout (title pages, contents, tables, index)
   use `look` with view `before_crop` and check that nothing is left out beside the red frame.
6. If you changed a crop, `process` again: the margins of other pages may follow, and it names those
   pages.
7. If the user wants the text proofread, do that now: see below.
8. If the user wants an EPUB, check its structure: see below.
9. `export` as the user asked (pdf, epub, text). It is refused while a page is in Review or an issue
   is not settled.
10. Report: the files, what you changed, and what waits for the user. `journal` and `issues` have the
   lists. When the user has settled the issues, go on from step 1.

## Setting up a book

unshelve's own tools process every page in the same way. Before that, find out on about a dozen
pages whether the standard tools and settings suit this book.

1. `sample` picks pages that differ and shows each with its crop box and as it comes out. If a kind of
   page is missing that the book has, such as openings of chapters with large or grey numbers, tables,
   pictures or an index, name some with `pages`. Name two or fewer to see them large.
2. Look for faults that would come back on other pages: print outside the box or shaved by it, letters
   that are broken, hollow or thin, dirt or the other side of the paper showing, photographs turned
   black and white, a page left grey, slanted or lying on its side.
3. For each fault, `steps` says which tools and settings there are and what they are good for. Try the
   likeliest with `try_step`, on the pages with the fault and on some ordinary ones: a cure must not
   spoil the others. If it helps, `set_step` with the reason: what you saw, on which pages, and what
   the change does. The user reads it as the account of how the book was processed.
4. `finish_setup`, also if everything stays as it is.

A fault on a single page is put right on that page later. Leave a step alone that the user has chosen.
If the same thing goes wrong on several pages and nothing cures it, `report_fault`: it is a defect of
unshelve. If you can change unshelve's code and the user wants that, repair it instead.

## Reasons for Review

| Reason | What to do |
|---|---|
| check crop, unusual size | Compare `look` with view `before_crop`. If print is cut off, or a hand, the scanner bed or the next page is included, set `crop_box`. If all is well, accept |
| ink on the crop edge | Letters may be cut off. `look` with view `before_crop` and `region` along the red frame. If print goes on beyond the frame, set `crop_box`. If it is a finger, a stain or the edge of a picture, accept |
| possible blank, uncertain blank | Look at the scan. Faint, mirrored or blurred text shows through from the other side: that is a blank page. Print of any size, even one line, is not. `mark_blank` or accept. A blank page can also be "order unconfirmed", which needs its own accept |
| order unconfirmed | No printed number confirms the page's place. Normal for title pages, pictures and chapter openings: check that the text runs on from the page before and into the next, then accept. For a blank page, what shows through should be the page on its other side |
| breaks page order | Look at the printed numbers of this page and its neighbours. If a number was only misread, accept. If a scan is missing or out of place, raise an issue: "missing scan" on the last page before the gap, with the printed numbers |
| duplicate scan | Always for the user. Compare the two copies and raise an issue on the one you would leave out, saying why it is the worse one |
| check your crop | The user set this crop, and the page has been turned differently since. Look with view `before_crop`. If the box still fits, accept; otherwise raise an issue |
| a step failed | Try another tool for the step, or raise an issue |
| not processed | The scan may be damaged. Process again; if that fails, raise an issue |
| issue: … | Raised already. `page_info` shows it. It waits for the user, or it is left to you |

A page comes back for a reason that was accepted before when its crop has changed since.

## What you may decide

- Make changes that can be undone, and say why each time. Everything you do goes into the book's
  journal, which the user reads.
- Where you are not sure, or can't fix a fault, `raise_issue`. The user settles it in the web app,
  and the export waits for that. Accepting a page to get the export through is worse than not
  exporting. A page that has an issue stays in Review for its other reasons too: they go when the
  user answers that the page is fine.
- The user knows only what you write in the issue. Name the page, what is wrong and where, how you
  know, and the one thing you would do.
- Missing and duplicate scans are always for the user.
- What the user has settled stays settled. Don't correct such a line or raise it again unless
  something new speaks for it.
- Keep what the user has set by hand on a page, unless they asked you to go over it.
- Never change or delete the scans.

## Proofreading

The text comes from character recognition, which misreads letters. You correct it to what is
printed, so the print decides, never your sense of what the author should have written: old
spelling, odd grammar and the printer's own errors stay.

1. `read_text` with `lines` gives every printed line with its number and its place.
2. Where a line looks wrong, `look` at the page with that place as `region`, a little larger.
3. `correct_text` with the misread words. A letter or two in a word, or a space, is changed at once,
   and so is the number of a footnote that is on the page: first at the footnote itself, if it is
   missing there too, then in the text. A larger change becomes an issue with your correction as the
   recommendation. Use `ask` for a small one that you can't make out for sure, above all in names,
   numbers and foreign words. Write letters that are set low like the first word here and
   digits that are set low like the second, always the same way in a book: "PAP_{All}", "R₁".
4. Where you can't tell what a line says, `raise_issue` with kind "text" and the `line`.

Corrections are kept apart from the recognised text and outlive processing the page again. Where one
no longer clearly fits, unshelve asks the user itself.

## Structuring the EPUB

unshelve finds the chapters, footnotes, paragraphs and pictures itself. Check them once the text is
read and corrected:

1. `structure` lists the title and author, the chapters, the footnotes that no mark in the text was
   found for, and the pages with pictures.
2. `set_details`: title and author as the title page has them, and the ISBN from the page with the
   copyright.
3. Compare the chapters with the contents page (`look`). If one is missing, misnamed or on the wrong
   page, give the whole corrected list to `set_outline`. If only a letter is misread, correct the
   text on the contents page instead.
4. For each footnote without a mark, `look` at the page. Usually the small number in the text was
   misread or missed: add it with `correct_text` at the end of its word ("grace." to "grace.7", or
   raised after another number: "12:32" to "12:32²"). Or the number before the footnote itself was
   misread. If the line is no footnote, use `set_lines`.
5. Look at the pages with pictures, and at tables, formulas and diagrams that `sheet` shows. What
   text can't show becomes a picture with `set_pictures`; dirt that was taken for a picture goes
   with no regions.
6. `structure` with `pages` says what each printed line is. Use it where a page looks unusual, and
   put wrong ones right with `set_lines`.

The export names what is still open. A footnote without a link is still in the book, so it holds
nothing back.

## Setting a crop by hand

`look` with view `before_crop` shows the page as the crop step gets it, with the present box in
red. The rulers count pixels of the full image, whatever the size of the picture. Read the box off
them (the frame is drawn just outside it), zooming in with `region` where an edge matters, and give it to `change_step` as `crop_box`:
left, top, right, bottom. Include all print with the page number and running header, and leave out
hands and the edges of the paper. The margins are made afterwards, so a tight box is right. If the
page then stands too far to one side, set `pad_px` of the step margin.

Stickers, stamps and handwriting are not print. Leave them out where the crop can do so without
cutting print, and name those pages in your report, as the user may want to keep them.
