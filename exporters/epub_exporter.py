"""EPUB: the book as running text, a file for each chapter.

What the text is made of (chapters, paragraphs, footnotes, pictures) comes
from pipeline.book; here it becomes XHTML. Footnotes stand at the end of the
file whose text refers to them, linked both ways, and the places where the
printed pages begin are kept, so that page numbers still lead somewhere.
"""
from __future__ import annotations

import io
import re
import uuid
from html import escape
from pathlib import Path

from exporters.ocr_text import page_texts, text_warning
from exporters.types import ExportResult
from pipeline.book.notation import as_html, plain

# What "embed_images" can be
PICTURES, NO_IMAGES, ALL_PAGES = "Pictures", "None", "All pages as fallback"
EMBED = (PICTURES, NO_IMAGES, ALL_PAGES)

_MAX_WIDTH = 1600
_LISTED = 10
_STYLE = """\
body { margin: 0 5%; line-height: 1.4; }
h1, h2, h3 { line-height: 1.2; text-align: center; page-break-after: avoid;
  break-after: avoid; }
h1 { margin: 2em 0 1.5em; }
h1 .label { display: block; font-size: 0.7em; font-weight: normal;
  margin-bottom: 0.5em; }
h2 { font-size: 1.2em; margin: 1.5em 0 0.7em; }
h3 { font-size: 1.05em; margin: 1.3em 0 0.6em; text-align: left; }
p { margin: 0; text-indent: 1.3em; }
p.flush { text-indent: 0; }
p.centre { text-align: center; text-indent: 0; margin: 1em 0; }
p.row, blockquote p.row { text-align: center; margin: 0.8em 0; }
p.item { text-indent: -1.3em; margin: 0.3em 0 0.3em 2.6em; }
p.entry { text-indent: -1.3em; margin-left: 1.3em; }
p.toc { text-indent: -1.3em; margin: 0.4em 0 0.4em 1.3em; }
p.toc span.author { font-size: 0.9em; }
blockquote { margin: 1em 1.5em; }
blockquote p { text-indent: 0; }
blockquote p + p { margin-top: 0.4em; }
figure { margin: 1.2em 0; text-align: center; page-break-inside: avoid;
  break-inside: avoid; }
figure img { max-width: 100%; max-height: 95vh; }
figcaption { font-size: 0.9em; margin: 0.5em 0; }
a.ref { font-size: 0.75em; vertical-align: super; line-height: 0;
  text-decoration: none; }
.notes { margin-top: 2em; padding-top: 0.8em; border-top: 1px solid;
  font-size: 0.9em; }
.notes p { text-indent: 0; margin-bottom: 0.4em; }
.missing { font-style: italic; }
.front p.flush { margin-top: 0.6em; }
.page { page-break-before: always; break-before: page; height: 1em; }
"""


def export_epub(project: dict, settings: dict, output_path: Path) -> ExportResult:
    """Write the book as an EPUB. With neither text nor page images to put in
    it, nothing is written."""
    from config import CACHE_DIR_NAME
    from pipeline.book.blocks import book_text
    from pipeline.book.layout import book_layout
    from pipeline.book.outline import book_outline
    from store.cache import ImageCache

    cache = ImageCache(Path(project["input_dir"]) / CACHE_DIR_NAME)
    embed = settings.get("embed_images") or PICTURES
    if embed not in EMBED:
        raise ValueError(f"Unknown value {embed} for embed_images; use one of "
                         f"{', '.join(EMBED)}.")
    has_text, warning = text_warning(project, cache, page_texts(project, cache))
    if not has_text and embed != ALL_PAGES:
        return ExportResult(None, warning)

    layout = book_layout(project, cache)
    outline = book_outline(project, layout)
    text = book_text(project, layout, outline, pictures=embed != NO_IMAGES,
                     pages=embed == ALL_PAGES)
    _Writer(project, settings, cache, text, embed).write(Path(output_path))
    if has_text:
        warning = " ".join(filter(None, (warning, _doubts(layout, outline))))
    return ExportResult(output_path, warning or None)


def _doubts(layout, outline) -> str:
    """What did not work out, for the user."""
    out = []
    loose = [note for note in layout.notes if not note.ref]
    if loose:
        pages = sorted({layout.sheets[note.sheet].position for note in loose})
        listed = ", ".join(map(str, pages[:_LISTED]))
        if len(pages) > _LISTED:
            listed += f" and {len(pages) - _LISTED} more"
        out.append(f"{len(loose)} of {len(layout.notes)} footnotes are in the "
                   f"book without a link from the text: scans {listed}.")
    if outline.lost:
        out.append("No page was found for these chapters: "
                   + "; ".join(outline.lost[:_LISTED]) + ".")
    lost = [str(sheet.position) for sheet in layout.sheets if sheet.lost]
    if lost:
        out.append("What was set by hand about lines or pictures no longer "
                   f"fits these scans: {', '.join(lost[:_LISTED])}.")
    return " ".join(out)


class _Writer:
    def __init__(self, project: dict, settings: dict, cache, text, embed: str):
        self.project, self.settings, self.cache = project, settings, cache
        self.text, self.embed = text, embed
        self.sheets = text.layout.sheets
        self.chapters = text.outline.chapters
        self.files = self._file_names()
        self.images: dict[tuple, str] = {}      # (sheet, box) -> file name
        # Where each page begins, as file and anchor
        self.pages = self._page_places()
        self.titled: set[int] = set()       # chapters whose title was written

    def _file_names(self) -> list[str]:
        names, number = [], 0
        for section in self.text.sections:
            number += bool(section.chapters)
            names.append(f"chapter_{number:03d}.xhtml" if section.chapters
                         else "front.xhtml")
        return names

    def _page_places(self) -> dict[int, str]:
        from pipeline.book.blocks import SIGNS
        return {int(sign[2]): f"{name}#p{self.sheets[int(sign[2])].position}"
                for name, section in zip(self.files, self.text.sections)
                for block in section.blocks
                for sign in SIGNS.finditer(block.text) if sign[2]}

    # ── The file ──────────────────────────────────────────────────────────────

    def write(self, path: Path) -> None:
        from ebooklib import epub
        title = self.settings.get("title") \
            or Path(self.project["input_dir"]).name or "Untitled"
        author = self.settings.get("author") or ""
        isbn = self.settings.get("isbn") or ""
        self.language = self.settings.get("language") or "en"

        book = self.book = epub.EpubBook()
        # The same for every export of the book, so that a reading app knows
        # a new file for a new version of the old one
        book.set_identifier("urn:uuid:" + str(uuid.uuid5(
            uuid.NAMESPACE_URL, f"unshelve/{isbn or title + '/' + author}")))
        book.set_title(title)
        book.set_language(self.language)
        if author:
            book.add_author(author)
        if isbn:
            book.add_metadata("DC", "identifier", isbn, {"id": "isbn"})
        self._accessibility()
        self._cover()

        style = epub.EpubItem(uid="style", file_name="style.css",
                              media_type="text/css", content=_STYLE.encode())
        book.add_item(style)
        documents = []
        for name, section in zip(self.files, self.text.sections):
            documents.append(self._document(epub, name, section, title))
            book.add_item(documents[-1])
        book.toc = self._contents(epub, title)
        book.add_item(epub.EpubNcx())
        nav = epub.EpubNav(title="Contents")
        nav.add_item(style)
        book.add_item(nav)
        # The printed contents are in the text, with links
        cover = ["cover"] if self.has_cover else []
        if cover:       # some reading apps leave out what is not "linear"
            book.get_item_with_id("cover").is_linear = True
        book.spine = [*cover, *([] if self.text.outline.contents
                                else ["nav"]), *documents]
        path.parent.mkdir(parents=True, exist_ok=True)
        epub.write_epub(str(path), book, {"raise_exceptions": True})

    def _accessibility(self) -> None:
        features = ["tableOfContents", "readingOrder", "structuralNavigation"]
        if any(sheet.label for sheet in self.sheets):
            features.append("pageBreakMarkers")
        modes = ["textual"] + ["visual"] * (self.embed != NO_IMAGES)
        for name, values in (("accessMode", modes),
                             ("accessibilityFeature", features),
                             ("accessibilityHazard", ["none"])):
            for value in values:
                self.book.add_metadata(None, "meta", value,
                                       {"property": f"schema:{name}"})

    def _cover(self) -> None:
        from config import images_dir
        chosen = self.settings.get("cover_image")
        pages = self.project.get("pages") or []
        places = [Path(chosen)] if chosen else []
        if pages:
            name = pages[0]["filename"]
            places += [self.cache.processed_path(name),
                       images_dir(Path(self.project["input_dir"])) / name]
        self.has_cover = False
        for place in places:
            image = _image(place)
            if image:
                data, kind = image
                self.book.set_cover(f"images/cover.{kind}", data)
                self.has_cover = True
                return

    def _contents(self, epub, title: str) -> list:
        """The chapters as the list that reading apps show, nested."""
        places = {number: f"{name}#ch{number + 1}"
                  for name, section in zip(self.files, self.text.sections)
                  for number in section.chapters}
        tree: list = []
        above: list[tuple[int, list]] = [(0, tree)]
        for number, chapter in enumerate(self.chapters):
            if number not in places:
                continue
            while above[-1][0] >= chapter.level:
                above.pop()
            below: list = []
            above[-1][1].append((plain(chapter.title), places[number],
                                 f"nav{number + 1}", below))
            above.append((chapter.level, below))

        def links(items):
            return [(epub.Section(text, href), links(below)) if below
                    else epub.Link(href, text, uid)
                    for text, href, uid, below in items]
        return links(tree) or [epub.Link(self.files[0], title, "nav0")]

    # ── One chapter ───────────────────────────────────────────────────────────

    def _document(self, epub, name: str, section, title: str):
        body = self._body(section)
        heading = self.chapters[section.chapters[0]].title \
            if section.chapters else title
        page = (
            '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops" '
            f'lang="{escape(self.language)}" '
            f'xml:lang="{escape(self.language)}">\n<head>\n'
            f"<title>{_text(plain(heading))}</title>\n"
            '<link rel="stylesheet" type="text/css" href="style.css"/>\n'
            "</head>\n<body" + ("" if section.chapters else ' class="front"')
            + f">\n{body}\n</body>\n</html>\n")
        marks = "".join(re.findall(r'<span epub:type="pagebreak".*?</span>', body))

        class Document(epub.EpubHtml):
            """Written as it is: ebooklib would build the page anew. It asks
            for the body to find the page numbers for its list of pages."""
            def get_content(self, default=None):
                return page.encode("utf-8")

            def get_body_content(self):
                return f"<div>{marks}</div>".encode("utf-8")

        return Document(title=plain(heading), file_name=name, lang=self.language)

    def _body(self, section) -> str:
        blocks, out, k = section.blocks, [], 0
        front = not section.chapters
        while k < len(blocks):
            block, count = blocks[k], 1
            if front and k and "\ue002" in block.text[:1]:
                out.append('<div class="page"></div>')
            if block.kind in ("label", "title"):
                count = 1 + (block.kind == "label" and k + 1 < len(blocks)
                             and blocks[k + 1].kind == "title")
                out.append(self._title(blocks[k:k + count]))
            elif block.kind == "quote":
                # A row of dots inside a quotation is part of it
                for more, other in enumerate(blocks[k + 1:], 2):
                    if other.kind not in ("quote", "row") \
                            or other.chapter is not None:
                        break
                    if other.kind == "quote":
                        count = more
                inside = "\n".join(
                    f"<p>{self._inline(b.text)}</p>" if b.kind == "quote"
                    else f'<p class="row">{self._inline(b.text)}</p>'
                    for b in blocks[k:k + count])
                out.append(f"{self._anchor(block)}<blockquote>\n{inside}\n"
                           f"</blockquote>")
            elif block.kind == "picture" and self.has_cover \
                    and block.box is None and block.chapter is None \
                    and self.sheets[block.sheet].cover \
                    and self.sheets[block.sheet].page["filename"] \
                    == self.project["pages"][0]["filename"]:
                out.append(self._page_marks(block))     # it is the cover
            elif block.kind == "picture" or block.kind == "caption" \
                    and k + 1 < len(blocks) and blocks[k + 1].kind == "picture":
                other = blocks[k + 1] if k + 1 < len(blocks) else None
                wanted = "picture" if block.kind == "caption" else "caption"
                # The caption after this picture can be that of the next
                count += bool(other and other.kind == wanted)
                out.append(self._figure(blocks[k:k + count]))
            else:
                out.append(self._block(block))
            k += count
        if section.notes:
            out.append(self._notes(section.notes))
        return "\n".join(filter(None, out))

    def _anchor(self, block) -> str:
        """Where the list of chapters leads to."""
        return "" if block.chapter is None \
            else f'<div id="ch{block.chapter + 1}"></div>'

    def _block(self, block) -> str:
        text, anchor = self._inline(block.text), self._anchor(block)
        if block.kind == "html":
            return anchor + self._page_marks(block) + _well_formed(
                re.sub("\ue002\\d+\ue003", "", block.text))
        if block.kind == "missing":
            number = self.sheets[block.sheet].position
            return (f'{anchor}{text}<p class="missing">[No text was recognised '
                    f'on scan {number}]</p>')
        if block.kind == "contents":
            return anchor + self._printed_contents(block)
        if block.kind == "heading":
            return f"{anchor}<h{block.level}>{text}</h{block.level}>"
        if not re.sub(r"<[^>]+>", "", text).strip():
            return f"{anchor}<div>{text}</div>" if text or anchor else ""
        kind = block.kind if block.kind != "para" \
            else "" if block.indented else "flush"
        style = f' class="{kind}"' if kind else ""
        return f"{anchor}<p{style}>{text}</p>"

    def _page_marks(self, block) -> str:
        return "".join(self._sign(m) for m in re.finditer(
            "\ue000(\\d+)\ue001|\ue002(\\d+)\ue003|(\ue004)", block.text)
            if m[2])

    def _title(self, blocks: list) -> str:
        """The chapter's title. In the words of the contents page where it
        says the same, since many books print titles in capitals."""
        from pipeline.book.blocks import SIGNS
        from pipeline.book.layout import _alike, _letters
        from pipeline.book.outline import strip_mark
        title = blocks[-1]
        label = blocks[0].text if len(blocks) > 1 else ""
        number = next((b.chapter for b in blocks if b.chapter is not None), None)
        text = title.text
        if number is None:
            number = next((n for n, c in enumerate(self.chapters)
                           if n not in self.titled and c.heading
                           and c.heading[0] == title.sheet), None)
        level = 1
        if number is not None:
            self.titled.add(number)
            chapter = self.chapters[number]
            mark, rest = strip_mark(chapter.title)
            rest = rest.lstrip(" :.")
            printed = _letters(SIGNS.sub("", text))
            signs = [sign[0] for sign in SIGNS.finditer(text)]
            before = "".join(s for s in signs if s[0] == "\ue002")
            after = "".join(s for s in signs if s[0] == "\ue000")
            whole = _alike(printed, _letters(chapter.title))
            if mark and whole > max(0.9, _alike(printed, _letters(rest))):
                label, text = before + mark, rest + after
            elif _alike(printed, _letters(rest)) > 0.9:
                text = before + rest + after
            if chapter.line and chapter.level > 1:
                level = 2
        anchor = next((self._anchor(b) for b in blocks
                       if b.chapter is not None), "")
        if not SIGNS.sub("", text).strip():
            text, label = label, ""
        shown = f'<span class="label">{self._inline(label)}</span> ' \
            if label else ""
        return f"{anchor}<h{level}>{shown}{self._inline(text)}</h{level}>"

    def _printed_contents(self, block) -> str:
        out = [self._page_marks(block)]
        for entry in block.entries:
            place = self.pages.get(entry.sheet)
            title = f'<a href="{place}">{_printed(entry.title)}</a>' if place \
                else _printed(entry.title)
            number = f" {_text(entry.number)}" if entry.number else ""
            author = f'<br/><span class="author">{_text(entry.author)}</span>' \
                if entry.author else ""
            out.append(f'<p class="toc">{title}{number}{author}</p>')
        return "\n".join(filter(None, out))

    def _figure(self, blocks: list) -> str:
        from pipeline.book.blocks import SIGNS
        out, anchor = [], ""
        caption = next((SIGNS.sub(" ", b.text).strip() for b in blocks
                        if b.kind == "caption"), "")
        for block in blocks:
            anchor += self._anchor(block)
            if block.kind == "caption":
                out.append(f"<figcaption>{self._inline(block.text)}</figcaption>")
                continue
            sheet = self.sheets[block.sheet]
            name = self._image_file(block)
            anchor += self._page_marks(block)
            if name:
                what = "Page" if block.box is None else "Picture on page"
                alt = caption or f"{what} {sheet.label or sheet.position}"
                out.append(f'<img src="{name}" alt="{escape(alt)}"/>')
        if not out:
            return anchor
        return f"{anchor}<figure>\n" + "\n".join(out) + "\n</figure>"

    def _notes(self, notes: list) -> str:
        out = ['<section class="notes" epub:type="footnotes">']
        for note in notes:
            paragraphs = [_printed(t) for t in self.text.note_texts[note.id]] or [""]
            mark = _text(note.mark or "*")
            if note.ref:
                mark = (f'<a href="#ref{note.id}" role="doc-backlink">{mark}'
                        f"</a>")
            inside = "".join(f"<p>{f'{mark} ' if k == 0 else ''}{text}</p>"
                             for k, text in enumerate(paragraphs))
            # Reading apps may show an aside only when its link is touched, so
            # a note without one must not be in it
            out.append(f'<aside epub:type="footnote" role="doc-footnote" '
                       f'id="note{note.id}">{inside}</aside>' if note.ref
                       else f'<div id="note{note.id}">{inside}</div>')
        return "\n".join(out + ["</section>"])

    # ── Text and images ───────────────────────────────────────────────────────

    def _inline(self, text: str) -> str:
        from pipeline.book.blocks import SIGNS
        out, at = [], 0
        for sign in SIGNS.finditer(text):
            out += [_printed(text[at:sign.start()]), self._sign(sign)]
            at = sign.end()
        return "".join(out + [_printed(text[at:])])

    def _sign(self, sign: re.Match) -> str:
        if sign[1]:
            note = self.text.layout.notes[int(sign[1]) - 1]
            return (f'<a class="ref" epub:type="noteref" role="doc-noteref" '
                    f'id="ref{note.id}" href="#note{note.id}">'
                    f"{_text(note.mark)}</a>")
        if sign[2]:
            sheet = self.sheets[int(sign[2])]
            place = f'id="p{sheet.position}"'
            if not sheet.label:
                return f"<span {place}></span>"
            return (f'<span epub:type="pagebreak" role="doc-pagebreak" {place} '
                    f'aria-label="{escape(sheet.label)}"></span>')
        return "<br/>"

    def _image_file(self, block) -> str | None:
        from ebooklib import epub
        key = (block.sheet, tuple(block.box) if block.box else None)
        if key not in self.images:
            sheet = self.sheets[block.sheet]
            image = _image(self.cache.processed_path(sheet.page["filename"]),
                           block.box)
            if not image:
                return None
            data, kind = image
            name = f"images/{len(self.images) + 1:04d}.{kind}"
            self.book.add_item(epub.EpubItem(
                uid=f"image{len(self.images) + 1}", file_name=name,
                media_type=f"image/{'jpeg' if kind == 'jpg' else kind}",
                content=data))
            self.images[key] = name
        return self.images[key]


def _image(path: Path, box=None) -> tuple[bytes, str] | None:
    """The page, or a part of it, as (bytes, file ending): PNG for black on
    white, which JPEG would blur and make larger."""
    from PIL import Image
    try:
        with Image.open(path) as image:
            image.load()
    except OSError:     # missing, or no image
        return None
    if box:
        left, top, right, bottom = (round(v) for v in box)
        image = image.crop((max(0, left - 8), max(0, top - 8),
                            min(image.width, right + 8),
                            min(image.height, bottom + 8)))
    if image.mode not in ("1", "L", "RGB"):
        image = image.convert("RGB")
    plain = len(image.getcolors() or []) <= 2
    if image.mode == "1":
        image = image.convert("L")
    if image.width > _MAX_WIDTH:
        image = image.resize((_MAX_WIDTH, round(
            image.height * _MAX_WIDTH / image.width)), Image.LANCZOS)
    out = io.BytesIO()
    if plain:
        image = image.convert("L")
        # In shades of grey only where the size was changed
        (image.quantize(16) if len(image.getcolors() or [0] * 3) > 2 else
         image.convert("1", dither=Image.Dither.NONE)).save(out, "PNG")
        return out.getvalue(), "png"
    image.save(out, "JPEG", quality=85, optimize=True)
    return out.getvalue(), "jpg"


def _text(text: str) -> str:
    """*text* for XHTML, without the characters that XML does not allow."""
    return escape(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\ue004\ufffe\uffff]",
                         "", text))


def _printed(text: str) -> str:
    """The same, with small letters set low as in print."""
    return as_html(_text(text))


def _well_formed(html: str) -> str:
    """HTML as a text recognition tool wrote it, as XHTML."""
    from lxml import etree
    from lxml import html as parser
    if not html.strip():
        return ""
    whole = parser.fragment_fromstring(html, create_parent="div")
    for element in whole.xpath("//script | //style"):
        element.drop_tree()
    return etree.tostring(whole, encoding="unicode", with_tail=False)
