"""Text exporter — plain text, Markdown, or HTML output."""
from __future__ import annotations
import html as html_mod
from pathlib import Path


from exporters.ocr_text import markup, page_texts, text_warning
from exporters.types import ExportResult
from pipeline.book.notation import plain


def _blocks_to_markdown(blocks: list[dict]) -> str:
    lines: list[str] = []
    for b in sorted(blocks, key=lambda x: x.get("reading_order", 0)):
        bt = b.get("block_type", "paragraph")
        text = b.get("text", "").strip()
        if not text:
            continue
        if bt == "heading_1":
            lines.append(f"# {text}\n")
        elif bt == "heading_2":
            lines.append(f"## {text}\n")
        elif bt == "table":
            lines.append(text + "\n")
        elif bt == "figure_caption":
            lines.append(f"*{text}*\n")
        else:
            lines.append(text + "\n")
    return "\n".join(lines)


def _blocks_to_html(blocks: list[dict]) -> str:
    lines: list[str] = ["<div class=\"page\">"]
    for b in sorted(blocks, key=lambda x: x.get("reading_order", 0)):
        bt = b.get("block_type", "paragraph")
        text = html_mod.escape(b.get("text", "").strip())
        if not text:
            continue
        if bt == "heading_1":
            lines.append(f"  <h1>{text}</h1>")
        elif bt == "heading_2":
            lines.append(f"  <h2>{text}</h2>")
        elif bt == "table":
            lines.append(f"  <pre>{text}</pre>")
        elif bt == "figure_caption":
            lines.append(f"  <figcaption>{text}</figcaption>")
        else:
            lines.append(f"  <p>{text}</p>")
    lines.append("</div>")
    return "\n".join(lines)


def export_text(project: dict, settings: dict, output_dir: Path) -> ExportResult:
    """Export OCR text to a file. Without any text nothing is written, so an
    earlier export is not replaced by an empty one."""
    from store.cache import ImageCache

    input_dir = Path(project["input_dir"])
    cache = ImageCache(input_dir / ".unshelve")
    fmt = settings.get("format", "Plain text")

    texts = page_texts(project, cache)
    has_text, warning = text_warning(project, cache, texts)
    if not has_text:
        return ExportResult(None, warning)
    ocr_by_index = {page["index"]: ocr for page, ocr in texts}

    # Determine OCR tool capability
    stage_configs = project.get("stage_configs", [])
    ocr_cfg = next((c for c in stage_configs if c["stage"] == "ocr"), None)
    ocr_tool = ocr_cfg["tool_name"] if ocr_cfg else "tesseract_tool"

    # Only Docling produces rich markup
    rich_capable = (ocr_tool == "docling_tool")
    if fmt in ("Markdown", "HTML") and not rich_capable:
        fmt = "Plain text"  # downgrade silently

    project_name = Path(input_dir).name or "document"
    ext = {"Plain text": "txt", "Markdown": "md", "HTML": "html"}.get(fmt, "txt")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{project_name}.{ext}"

    parts: list[str] = []
    for page in project.get("pages", []):
        if page.get("is_blank"):
            parts.append("")
            continue
        ocr = ocr_by_index[page["index"]]
        if ocr is None:
            parts.append(f"[page {page['index'] + 1}: no OCR data]")
            continue

        if fmt == "Markdown":
            parts.append(markup(ocr, "markdown")
                         or _blocks_to_markdown(ocr.get("blocks") or [])
                         or ocr.get("full_text", ""))
        elif fmt == "HTML":
            parts.append(markup(ocr, "html")
                         or _blocks_to_html(ocr.get("blocks") or []))
        else:
            parts.append(plain(ocr.get("full_text", "")))

    separator = "\n\n---\n\n" if fmt == "Markdown" else ("\n\n" if fmt == "HTML" else "\n\n")

    if fmt == "HTML":
        body = separator.join(parts)
        content = (
            "<!DOCTYPE html>\n<html>\n<head>"
            f"<meta charset=\"utf-8\"><title>{html_mod.escape(project_name)}</title>"
            "</head>\n<body>\n" + body + "\n</body>\n</html>"
        )
    else:
        content = separator.join(parts)

    out_path.write_text(content, encoding="utf-8")
    return ExportResult(out_path, warning)
