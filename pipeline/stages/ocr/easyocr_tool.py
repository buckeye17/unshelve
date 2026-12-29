"""OCR via EasyOCR — multilingual support with bounding-box output."""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult, OcrResult, OcrUnavailable

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "lang",
        "type": "select",
        "label": "Language",
        "options": ["en", "fr", "de", "es", "it", "pt", "nl", "ch_sim", "ch_tra", "ja", "ko"],
        "default": "en",
        "about": "The language of the book.",
    },
    {
        "name": "paragraph",
        "type": "checkbox",
        "label": "Group into paragraphs",
        "default": True,
    },
]

# Written without spaces between words
_UNSPACED = {"ch_sim", "ch_tra", "ja"}

# Marks without a letter or digit are mostly dust on the scan unless the
# reader is reasonably sure of them.
_MIN_MARK_CONFIDENCE = 0.3

_readers: dict = {}  # one per language, loaded on first use and kept


def load_reader(lang: str = "en"):
    """The process's EasyOCR reader for *lang* (slow to load, holds GPU
    memory), shared with page-number and blank-page detection."""
    if lang not in _readers:
        import easyocr
        from config import gpu_available
        _readers[lang] = easyocr.Reader([lang], gpu=gpu_available(),
                                        verbose=False)
    return _readers[lang]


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
    from pipeline.stages.ocr.text_layout import layout_text
    lang = params.get("lang", "en")
    try:
        reader = load_reader(lang)
    except ImportError as exc:
        raise OcrUnavailable(f"EasyOCR is not installed ({exc}).") from exc

    # Read word by word instead of letting EasyOCR join a line into long
    # strips: it reads single words more accurately, and the PDF text layer
    # gets a box per word.
    spaced = lang not in _UNSPACED
    options = {"width_ths": 0.0, "add_margin": 0.05} if spaced else {}
    words, confidences = [], []
    for points, text, conf in reader.readtext(
            image, paragraph=False, batch_size=16, **options):
        text = text.strip()
        if not text or (conf < _MIN_MARK_CONFIDENCE
                        and not any(c.isalnum() for c in text)):
            continue
        xs = [int(p[0]) for p in points]
        ys = [int(p[1]) for p in points]
        words.append({"bbox": (min(xs), min(ys), max(xs), max(ys)),
                      "text": text})
        confidences.append(float(conf))

    full_text, blocks, ordered = layout_text(
        words, bool(params.get("paragraph", True)), " " if spaced else "")
    return OcrResult(
        full_text=full_text, blocks=blocks, words=ordered,
        structured_markup=None, language_detected=lang,
        confidence=round(float(np.mean(confidences)), 3) if confidences else None,
    )


TOOL: ToolSpec = {
    "stage": "ocr",
    "name": "easyocr_tool",
    "display_name": "EasyOCR",
    "about": "Less exact than the standard. For Korean, or where the "
             "standard tool reads a book badly.",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
    "run_ocr": run_ocr,
}
