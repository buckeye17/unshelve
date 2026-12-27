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
    unshelve look "C:\Books\My Book" 12 --view before_crop --region 0,0,900,700
    unshelve change-step "C:\Books\My Book" 12 crop --values crop_box=197,590,1530,1884 --why "..."
    unshelve change-step "C:\Books\My Book" 12 crop --automatic --why "..."
    unshelve mark-blank "C:\Books\My Book" 6,10 --why "Only show-through"
    unshelve export "C:\Books\My Book" epub --settings title="My Book" author="A. Writer"

`unshelve <command> --help` has the details of each.

## Order of work

1. `status`: what is done, what is waiting.
2. `set_step`: turn the step `ocr` on, unless the user wants a PDF without text.
3. `process`. A book of 280 pages takes some minutes. If it stops halfway, process again: finished
   pages are kept.
4. Go through the pages in Review, using `page_info` and `look`. Fix, accept or leave each one.
5. Look over the whole book with `sheet`, 12 pages at a time, for faults nobody flagged: a cut-off
   line, a missing page number, a tilted page, a finger or part of the next page, a page that is
   too dark or washed out. Use `look` where something seems wrong. Print that lies wholly outside
   the crop is not flagged: on pages with an unusual layout (title pages, contents, tables, index)
   use `look` with view `before_crop` and check that nothing is left out beside the red frame.
6. If you changed a crop, `process` again: the margins of other pages may follow, and it names those
   pages. Then `export` as the user asked (pdf, epub, text). It is refused while a page is in Review.
7. Report: the files, what you changed, and what waits for the user. `journal` has the list.

## Reasons for Review

| Reason | What to do |
|---|---|
| check crop, unusual size | Compare `look` with view `before_crop`. If print is cut off, or a hand, the scanner bed or the next page is included, set `crop_box`. If all is well, accept |
| ink on the crop edge | Letters may be cut off. `look` with view `before_crop` and `region` along the red frame. If print goes on beyond the frame, set `crop_box`. If it is a finger, a stain or the edge of a picture, accept |
| possible blank, uncertain blank | Look at the scan. Faint, mirrored or blurred text shows through from the other side: that is a blank page. Print of any size, even one line, is not. `mark_blank` or accept. A blank page can also be "order unconfirmed", which needs its own accept |
| order unconfirmed | No printed number confirms the page's place. Normal for title pages, pictures and chapter openings: check that the text runs on from the page before and into the next, then accept. For a blank page, what shows through should be the page on its other side |
| breaks page order | Look at the printed numbers of this page and its neighbours. If a number was only misread, accept. If a scan is missing or out of place, leave it for the user |
| duplicate scan | Always for the user |
| a step failed | Try another tool for the step, or leave it for the user |
| not processed | The scan may be damaged. Process again; if that fails, leave it for the user |

## What you may decide

- Make changes that can be undone, and say why each time. Everything you do goes into the book's
  journal, which the user reads.
- Leave a page in Review when you are not sure. The user settles it in the web app, and the export
  has to wait for that. Accepting a page to get the export through is worse than not exporting.
- Missing and duplicate scans are always for the user.
- A fault you can't fix and that is not in Review: don't export. Tell the user the page and what
  is wrong with it.
- Keep what the user has set by hand on a page, unless they asked you to go over it.
- Never change or delete the scans.

## Setting a crop by hand

`look` with view `before_crop` shows the page as the crop step gets it, with the present box in
red. The rulers count pixels of the full image, whatever the size of the picture. Read the box off
them (the frame is drawn just outside it), zooming in with `region` where an edge matters, and give it to `change_step` as `crop_box`:
left, top, right, bottom. Include all print with the page number and running header, and leave out
hands and the edges of the paper. The margins are made afterwards, so a tight box is right. If the
page then stands too far to one side, set `pad_px` of the step margin.

Stickers, stamps and handwriting are not print. Leave them out where the crop can do so without
cutting print, and name those pages in your report, as the user may want to keep them.
