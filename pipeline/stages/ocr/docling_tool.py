"""OCR via IBM Docling — rich layout analysis with structured markup output."""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult, OcrResult, TextBlock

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
    try:
        import tempfile
        from pathlib import Path
        from PIL import Image

        fmt = params.get("output_format", "markdown")
        converter = _load_converter()

        # Docling works from file paths; save to a temp file
        pil = Image.fromarray(image)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
            tmp_path = Path(fh.name)
        pil.save(tmp_path)

        result = converter.convert(str(tmp_path))
        doc = result.document

        # Plain text
        full_text = doc.export_to_text()

        # Structured markup
        if fmt == "markdown":
            structured_markup = doc.export_to_markdown()
        elif fmt == "html":
            structured_markup = doc.export_to_html()
        else:
            structured_markup = None

        # Extract text blocks with approximate bboxes where available
        blocks: list[TextBlock] = []
        for i, item in enumerate(doc.texts):
            text = item.text.strip() if hasattr(item, "text") else ""
            if not text:
                continue
            bbox = (0, 0, image.shape[1], image.shape[0])
            if hasattr(item, "prov") and item.prov:
                prov = item.prov[0]
                if hasattr(prov, "bbox"):
                    b = prov.bbox
                    bbox = (int(b.l), int(b.t), int(b.r), int(b.b))
            label = getattr(item, "label", "paragraph")
            block_type = {
                "title": "heading_1",
                "section_header": "heading_2",
                "text": "paragraph",
                "table": "table",
                "figure": "figure_caption",
            }.get(str(label).lower(), "paragraph")
            blocks.append(TextBlock(bbox=bbox, text=text, block_type=block_type, reading_order=i))

        tmp_path.unlink(missing_ok=True)

        return OcrResult(
            full_text=full_text,
            blocks=blocks if blocks else None,
            structured_markup=structured_markup,
            language_detected="en",
            confidence=None,
        )
    except ImportError:
        return OcrResult(full_text="[docling not installed]", blocks=None,
                         structured_markup=None, language_detected="en", confidence=None)
    except Exception as exc:
        return OcrResult(full_text=f"[Docling error: {exc}]", blocks=None,
                         structured_markup=None, language_detected="en", confidence=None)


TOOL: ToolSpec = {
    "stage": "ocr",
    "name": "docling_tool",
    "display_name": "Docling OCR",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
}
