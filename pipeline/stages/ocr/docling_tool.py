"""OCR via IBM Docling — rich layout analysis with structured markup output."""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import (ToolSpec, ToolResult, OcrResult,
                                       OcrUnavailable, TextBlock)

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "output_format",
        "type": "select",
        "label": "Output format",
        "options": ["markdown", "html", "text"],
        "default": "markdown",
    },
]

_converter = None  # lazy global cache


def _load_converter():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter
        _converter = DocumentConverter()
    return _converter


def compute(image: np.ndarray, params: dict) -> ToolResult:
    fmt = params.get("output_format", "markdown")
    return ToolResult(
        stage="ocr", tool_name="docling_tool",
        params={"output_format": fmt},
        confidence=None, warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return image


def run_ocr(image: np.ndarray, params: dict) -> OcrResult:
    import tempfile
    from pathlib import Path
    from PIL import Image

    fmt = params.get("output_format", "markdown")
    try:
        converter = _load_converter()
    except ImportError as exc:
        raise OcrUnavailable(f"Docling is not installed ({exc}).") from exc

    # Docling works from file paths; save to a temp file
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "page.png"
        Image.fromarray(image).save(path)
        doc = converter.convert(str(path)).document

    structured_markup = None
    if fmt == "markdown":
        structured_markup = doc.export_to_markdown()
    elif fmt == "html":
        structured_markup = doc.export_to_html()

    # Text blocks with approximate boxes where available
    h_px, w_px = image.shape[:2]
    blocks: list[TextBlock] = []
    for i, item in enumerate(doc.texts):
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        bbox = (0, 0, w_px, h_px)
        if getattr(item, "prov", None):
            # Docling's page may be scaled, and measured from the bottom
            prov = item.prov[0]
            size = doc.pages[prov.page_no].size
            b = prov.bbox.to_top_left_origin(size.height)
            sx, sy = w_px / size.width, h_px / size.height
            bbox = (int(b.l * sx), int(b.t * sy), int(b.r * sx), int(b.b * sy))
        block_type = {
            "title": "heading_1",
            "section_header": "heading_2",
            "table": "table",
            "caption": "figure_caption",
        }.get(getattr(item.label, "value", str(item.label)), "paragraph")
        blocks.append(TextBlock(bbox=bbox, text=text, block_type=block_type,
                                reading_order=i))

    return OcrResult(
        full_text=doc.export_to_text(), blocks=blocks or None, words=None,
        structured_markup=structured_markup, language_detected="en",
        confidence=None,
    )


TOOL: ToolSpec = {
    "stage": "ocr",
    "name": "docling_tool",
    "display_name": "Docling OCR",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
    "run_ocr": run_ocr,
}
