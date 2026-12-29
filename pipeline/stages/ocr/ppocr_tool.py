"""OCR via PP-OCRv6, PaddleOCR's text models, run on PyTorch by RapidOCR.

One model reads English, some 45 other languages in the Latin alphabet,
Chinese and Japanese, so there is no language to choose. tests/compare_ocr.py
compares it with the other engines.
"""
from __future__ import annotations
import unicodedata
import warnings
from pathlib import Path

import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult, OcrResult, OcrUnavailable

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "paragraph",
        "type": "checkbox",
        "label": "Group into paragraphs",
        "default": True,
    },
]

# Downloaded on first use (about 140 MB). Outside the Python environment,
# where reinstalling RapidOCR would delete them.
MODEL_DIR = Path.home() / ".cache" / "unshelve" / "rapidocr"

_engine = None  # loaded on first use and kept


# Every run would print it, and there is nothing to do about it
warnings.filterwarnings("ignore", message="Using padding='same' with even")


def _load_engine():
    global _engine
    if _engine is None:
        from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
        from config import gpu_available
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        params = {
            "Global.model_root_dir": str(MODEL_DIR),
            "Global.log_level": "error",
            "Global.return_word_box": True,
            "Global.use_cls": False,        # the pages are upright by now
            "EngineConfig.torch.use_cuda": gpu_available(),
        }
        for part in ("Det", "Rec"):
            params |= {f"{part}.engine_type": EngineType.TORCH,
                       f"{part}.ocr_version": OCRVersion.PPOCRV6,
                       f"{part}.model_type": ModelType.MEDIUM}
        engine = RapidOCR(params=params)
        # Now rather than on the first page, so that a failed download is
        # reported once and not for every page
        engine._load_det_model()
        engine._load_rec_model()
        _engine = engine
    return _engine


def compute(image: np.ndarray, params: dict) -> ToolResult:
    return ToolResult(
        stage="ocr", tool_name="ppocr_tool",
        params={"paragraph": bool(params.get("paragraph", True))},
        confidence=None, warnings=[],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return image


def _unspaced(words: list[dict]) -> bool:
    """Whether the page is mostly in a script written without spaces."""
    letters = [c for w in words for c in w["text"] if c.isalpha()]
    east_asian = sum(unicodedata.east_asian_width(c) == "W" for c in letters)
    return east_asian > len(letters) / 2


def _read_snippets(engine, images: list[np.ndarray]) -> list[tuple[str, float]]:
    """(text, score) of small images that hold one piece of text each."""
    from rapidocr.ch_ppocr_rec.typings import TextRecInput
    read = engine.text_rec(TextRecInput(img=images, return_word_box=False))
    return list(zip(read.txts, read.scores))


def run_ocr(image: np.ndarray, params: dict) -> OcrResult:
    from pipeline.stages.ocr.footnote_marks import put_back, take_marks
    from pipeline.stages.ocr.text_layout import layout_text
    from pipeline.stages.ocr.word_boxes import fit_to_print, ink_mask
    from pipeline.stages.ocr.word_fixes import fix_words
    try:
        engine = _load_engine()
    except ImportError as exc:
        raise OcrUnavailable(f"RapidOCR is not installed ({exc}).") from exc
    except Exception as exc:
        raise OcrUnavailable(
            f"PP-OCRv6 could not be loaded ({exc}). Its models are downloaded "
            f"on first use, which needs an internet connection.") from exc

    marks, image, ink = take_marks(
        image, ink_mask(image), lambda images: _read_snippets(engine, images))
    lines, confidences = [], []
    # RapidOCR takes colours in OpenCV's order
    found = engine(image[..., ::-1].copy())
    # On a page without text its word_results hold a placeholder, not words
    for printed_line in found.word_results if found.boxes is not None else ():
        line = []
        for text, confidence, corners in printed_line:
            if corners is None or not text.strip():
                continue
            xs, ys = zip(*corners)
            line.append({"bbox": (int(min(xs)), int(min(ys)),
                                  int(max(xs)), int(max(ys))),
                         "text": text.strip()})
            confidences.append(float(confidence))
        lines.append(sorted(line, key=lambda w: w["bbox"][0]))

    words = put_back([word for line in fit_to_print(fix_words(lines, ink), ink)
                      for word in line], marks)
    full_text, blocks, ordered = layout_text(
        words, bool(params.get("paragraph", True)),
        "" if _unspaced(words) else " ")
    return OcrResult(
        full_text=full_text, blocks=blocks, words=ordered,
        structured_markup=None, language_detected="",
        confidence=round(float(np.mean(confidences)), 3) if confidences else None,
    )


TOOL: ToolSpec = {
    "stage": "ocr",
    "name": "ppocr_tool",
    "display_name": "PP-OCRv6",
    "about": "Reads Latin script in about 45 languages, Chinese and "
             "Japanese. The standard.",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
    "run_ocr": run_ocr,
}
