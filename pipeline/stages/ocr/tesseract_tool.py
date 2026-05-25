"""OCR via Tesseract 5 (LSTM engine) using pytesseract."""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult, OcrResult, TextBlock

PARAMETER_SCHEMA: list[dict] = [
    {
        "name": "lang",
        "type": "select",
        "label": "Language",
        "options": ["eng", "fra", "deu", "spa", "ita", "por", "nld"],
        "default": "eng",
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
    """OCR params are fixed at compute time; the actual OCR runs in apply()."""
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
    try:
        import pytesseract
        from PIL import Image
        lang = params.get("lang", "eng")
        psm = params.get("psm", "3")
        config = f"--oem 3 --psm {psm}"

        pil_img = Image.fromarray(image)

        # Get plain text
        full_text = pytesseract.image_to_string(pil_img, lang=lang, config=config)

        # Get hOCR for block locations
        hocr = pytesseract.image_to_data(pil_img, lang=lang, config=config,
                                          output_type=pytesseract.Output.DICT)
        blocks: list[TextBlock] = []
        order = 0
        n = len(hocr["text"])
        for i in range(n):
            text = hocr["text"][i].strip()
            if not text:
                continue
            conf = float(hocr["conf"][i]) if hocr["conf"][i] != -1 else 0.0
            if conf < 10:
                continue
            x, y, w, h = int(hocr["left"][i]), int(hocr["top"][i]), int(hocr["width"][i]), int(hocr["height"][i])
            blocks.append(TextBlock(
                bbox=(x, y, x + w, y + h),
                text=text,
                block_type="paragraph",
                reading_order=order,
            ))
            order += 1

        # Estimate overall confidence
        confs = [float(c) for c in hocr["conf"] if c != -1 and float(c) >= 0]
        overall_conf = float(np.mean(confs)) / 100.0 if confs else None

        return OcrResult(
            full_text=full_text,
            blocks=blocks if blocks else None,
            structured_markup=None,
            language_detected=lang,
            confidence=round(overall_conf, 3) if overall_conf is not None else None,
        )
    except ImportError:
        return OcrResult(full_text="[pytesseract not installed]", blocks=None,
                         structured_markup=None, language_detected="eng", confidence=None)
    except Exception as exc:
        return OcrResult(full_text=f"[Tesseract error: {exc}]", blocks=None,
                         structured_markup=None, language_detected="eng", confidence=None)


TOOL: ToolSpec = {
    "stage": "ocr",
    "name": "tesseract_tool",
    "display_name": "Tesseract OCR",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
}
