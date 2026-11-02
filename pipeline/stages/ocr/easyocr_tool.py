"""OCR via EasyOCR — multilingual support with bounding-box output."""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult, OcrResult, TextBlock

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "lang",
        "type": "select",
        "label": "Language",
        "options": ["en", "fr", "de", "es", "it", "pt", "nl", "ch_sim", "ch_tra", "ja", "ko"],
        "default": "en",
    },
    {
        "name": "paragraph",
        "type": "checkbox",
        "label": "Group into paragraphs",
        "default": True,
    },
]

_reader = None  # lazy global cache


def _load_reader(lang: str):
    global _reader
    # Re-create reader if language changed
    if _reader is None:
        import easyocr
        from config import gpu_available
        _reader = easyocr.Reader([lang], gpu=gpu_available())
    return _reader


def compute(image: np.ndarray, params: dict) -> ToolResult:
    lang = params.get("lang", "en")
    paragraph = bool(params.get("paragraph", True))
    return ToolResult(
        stage="ocr", tool_name="easyocr_tool",
        params={"lang": lang, "paragraph": paragraph},
        confidence=None, warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return image


def run_ocr(image: np.ndarray, params: dict) -> OcrResult:
    try:
        lang = params.get("lang", "en")
        paragraph = bool(params.get("paragraph", True))
        reader = _load_reader(lang)
        results = reader.readtext(image, paragraph=paragraph)

        texts: list[str] = []
        blocks: list[TextBlock] = []
        confidences: list[float] = []

        for i, item in enumerate(results):
            bbox_pts, text, conf = item
            text = text.strip()
            if not text:
                continue
            xs = [int(p[0]) for p in bbox_pts]
            ys = [int(p[1]) for p in bbox_pts]
            blocks.append(TextBlock(
                bbox=(min(xs), min(ys), max(xs), max(ys)),
                text=text,
                block_type="paragraph",
                reading_order=i,
            ))
            texts.append(text)
            confidences.append(float(conf))

        full_text = "\n".join(texts)
        overall_conf = float(np.mean(confidences)) if confidences else None

        return OcrResult(
            full_text=full_text,
            blocks=blocks if blocks else None,
            structured_markup=None,
            language_detected=lang,
            confidence=round(overall_conf, 3) if overall_conf is not None else None,
        )
    except ImportError:
        return OcrResult(full_text="[easyocr not installed]", blocks=None,
                         structured_markup=None, language_detected="en", confidence=None)
    except Exception as exc:
        return OcrResult(full_text=f"[EasyOCR error: {exc}]", blocks=None,
                         structured_markup=None, language_detected="en", confidence=None)


TOOL: ToolSpec = {
    "stage": "ocr",
    "name": "easyocr_tool",
    "display_name": "EasyOCR",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
}
