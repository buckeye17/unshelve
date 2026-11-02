"""EPUB exporter using ebooklib."""
from __future__ import annotations
import html as html_mod
import io
import uuid
from pathlib import Path

import numpy as np


def export_epub(project: dict, settings: dict, output_path: Path) -> None:
    """Generate an EPUB from the project's OCR results."""
    try:
        from ebooklib import epub
    except ImportError:
        raise RuntimeError("ebooklib is not installed. Run: uv add ebooklib")

    from store.cache import ImageCache, load_image
    from config import images_dir

    input_dir = Path(project["input_dir"])
    img_dir = images_dir(input_dir)
    cache = ImageCache(input_dir / ".unshelve")

    title = settings.get("title") or Path(input_dir).name or "Untitled"
    author = settings.get("author") or "Unknown"
    language = settings.get("language") or "en"
    isbn = settings.get("isbn") or ""
    embed_mode = settings.get("embed_images", "None")

    book = epub.EpubBook()
    book.set_identifier(f"unshelve-{uuid.uuid4().hex[:8]}")
    book.set_title(title)
    book.set_language(language)
    book.add_author(author)
    if isbn:
        book.add_metadata("DC", "identifier", isbn, {"id": "isbn"})

    # Cover image
    cover_path = settings.get("cover_image")
    if cover_path and Path(cover_path).exists():
        cover_bytes = Path(cover_path).read_bytes()
        book.set_cover("cover.jpg", cover_bytes)
    elif project.get("pages"):
        first = project["pages"][0]
        proc = cache.processed_path(first["filename"])
        raw = img_dir / first["filename"]
        src = proc if proc.exists() else raw
        if src.exists():
            book.set_cover("cover.jpg", src.read_bytes())

    # OCR tool capability
    stage_configs = project.get("stage_configs", [])
    ocr_cfg = next((c for c in stage_configs if c["stage"] == "ocr"), None)
    ocr_tool = (ocr_cfg["tool_name"] if ocr_cfg else "tesseract_tool")
    rich_capable = (ocr_tool == "docling_tool")

    chapters: list[epub.EpubHtml] = []
    for page in project.get("pages", []):
        if page.get("is_blank"):
            continue
        idx = page["index"] + 1
        filename = page["filename"]

        ocr = cache.load_ocr(filename)
        if ocr:
            if rich_capable and ocr.get("structured_markup"):
                body_html = ocr["structured_markup"]
            elif ocr.get("blocks"):
                body_html = _blocks_to_html(ocr["blocks"])
            else:
                body_html = f"<p>{html_mod.escape(ocr.get('full_text', ''))}</p>"
        else:
            body_html = f"<p>[No OCR data for page {idx}]</p>"

        # Optionally embed page image
        if embed_mode == "All pages as fallback":
            img_tag = _embed_page_image(book, cache, filename, idx)
            body_html = img_tag + body_html

        ch = epub.EpubHtml(
            title=f"Page {idx}",
            file_name=f"page_{idx:04d}.xhtml",
            lang=language,
            content=f'<html><body>{body_html}</body></html>',
        )
        book.add_item(ch)
        chapters.append(ch)

    # Spine & TOC
    book.spine = ["nav"] + chapters
    book.toc = tuple(epub.Link(ch.file_name, ch.title, f"page-{i}") for i, ch in enumerate(chapters))
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(output_path), book, {})


def _blocks_to_html(blocks: list[dict]) -> str:
    lines: list[str] = []
    for b in sorted(blocks, key=lambda x: x.get("reading_order", 0)):
        bt = b.get("block_type", "paragraph")
        text = html_mod.escape(b.get("text", "").strip())
        if not text:
            continue
        if bt == "heading_1":
            lines.append(f"<h1>{text}</h1>")
        elif bt == "heading_2":
            lines.append(f"<h2>{text}</h2>")
        elif bt == "table":
            lines.append(f"<pre>{text}</pre>")
        elif bt == "figure_caption":
            lines.append(f"<figcaption>{text}</figcaption>")
        else:
            lines.append(f"<p>{text}</p>")
    return "\n".join(lines)


def _embed_page_image(book, cache, filename: str, idx: int) -> str:
    """Add a page image as an EpubImage item and return an <img> tag."""
    try:
        from ebooklib import epub
        proc = cache.processed_path(filename)
        if not proc.exists():
            return ""
        img_bytes = proc.read_bytes()
        img_id = f"img_page_{idx:04d}"
        img_item = epub.EpubImage()
        img_item.id = img_id
        img_item.file_name = f"images/page_{idx:04d}.png"
        img_item.media_type = "image/png"
        img_item.content = img_bytes
        book.add_item(img_item)
        return f'<img src="images/page_{idx:04d}.png" alt="Page {idx}" style="max-width:100%"/>\n'
    except Exception:
        return ""
