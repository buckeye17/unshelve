"""OCR via Tesseract 5 (LSTM engine) using pytesseract."""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import (ToolSpec, ToolResult, OcrResult,
                                       OcrUnavailable, Word)

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "lang",
        "type": "select",
        "label": "Language",
        "options": ["eng", "fra", "deu", "spa", "ita", "por", "nld"],
        "default": "eng",
        "about": "The language of the book.",
    },
    {
        "name": "psm",
        "type": "select",
        "label": "Page Segmentation Mode",
        "options": ["3", "6", "11", "12"],
        "default": "3",
    },
]


def compute(image: np.ndarray, params: dict) -> ToolResult:
    """OCR params are fixed at compute time; the actual OCR runs in run_ocr()."""
    lang = params.get("lang", "eng")
    psm = params.get("psm", "3")
    return ToolResult(
        stage="ocr", tool_name="tesseract_tool",
        params={"lang": lang, "psm": psm},
        confidence=None, warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    """apply() for OCR stages returns the image unchanged; OCR results are
    accessed via run_ocr() below and stored separately in the cache."""
    return image


def run_ocr(image: np.ndarray, params: dict) -> OcrResult:
    """Run Tesseract and return a structured OcrResult."""
    from PIL import Image
    try:
        import pytesseract
    except ImportError as exc:
        raise OcrUnavailable(f"pytesseract is not installed ({exc}).") from exc

    lang = params.get("lang", "eng")
    try:
        data = pytesseract.image_to_data(
            Image.fromarray(image), lang=lang,
            config=f"--oem 3 --psm {params.get('psm', '3')}",
            output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError as exc:
        raise OcrUnavailable(
            "Tesseract is not installed on this computer. Choose PP-OCRv6 "
            "for the OCR stage in Settings.") from exc

    # Tesseract has already worked out the reading order and paragraphs
    words: list[Word] = []
    confidences: list[float] = []
    paragraphs: dict[tuple, dict[int, list[dict]]] = {}
    lines: dict[tuple, int] = {}
    for i, text in enumerate(data["text"]):
        text = text.strip()
        conf = float(data["conf"][i])
        if not text or conf < 10:
            continue
        x, y = int(data["left"][i]), int(data["top"][i])
        paragraph = (data["block_num"][i], data["par_num"][i])
        line = lines.setdefault((*paragraph, data["line_num"][i]), len(lines))
        word = Word(bbox=(x, y, x + int(data["width"][i]),
                          y + int(data["height"][i])), text=text, line=line)
        words.append(word)
        confidences.append(conf / 100.0)
        paragraphs.setdefault(paragraph, {}).setdefault(line, []).append(word)

    from pipeline.stages.ocr.text_layout import make_block
    blocks = [make_block(list(group.values()), i)
              for i, group in enumerate(paragraphs.values())]
    return OcrResult(
        full_text="\n\n".join(b["text"] for b in blocks),
        blocks=blocks, words=words,
        structured_markup=None, language_detected=lang,
        confidence=round(float(np.mean(confidences)), 3) if confidences else None,
    )


TOOL: ToolSpec = {
    "stage": "ocr",
    "name": "tesseract_tool",
    "display_name": "Tesseract OCR",
    "about": "Needs the program Tesseract on this computer. Another "
             "reading for books that the standard tool reads badly.",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
    "run_ocr": run_ocr,
}
