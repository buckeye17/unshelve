"""PDF exporter using fpdf2 + Pillow."""
from __future__ import annotations
import io
from itertools import groupby
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from PIL import Image
from fpdf import FPDF
from fpdf.enums import TextMode
from fpdf.errors import FPDFUnicodeEncodingException

from exporters.ocr_text import page_texts, text_warning
from exporters.types import ExportResult
from pipeline.book.notation import searchable


_PAGE_SIZES_MM = {
    "A4": (210.0, 297.0),
    "Letter": (215.9, 279.4),
}


# The resolution the scale stage makes pages for (uniform_scale)
_PROCESSED_DPI = 300


def _get_page_dims(settings: dict, pages: list[dict],
                   margins: tuple[float, float, float, float],
                   ) -> tuple[float, float]:
    """(width, height) of the PDF's pages in mm. *margins* are left, top,
    right, bottom."""
    ps = settings.get("page_size", "A4")
    if ps == "Custom":
        size = (float(settings.get("custom_width_mm") or 0),
                float(settings.get("custom_height_mm") or 0))
        if min(size) <= 0:
            raise ValueError("Enter a width and a height for the custom page size.")
        return size
    if ps == "Detected":
        # The book's own page; margins go around it
        from pipeline.book.blank_pages import blank_canvas_size
        w, h = blank_canvas_size(pages)
        left, top, right, bottom = margins
        return (w * 25.4 / _PROCESSED_DPI + left + right,
                h * 25.4 / _PROCESSED_DPI + top + bottom)
    return _PAGE_SIZES_MM[ps]


def _convert_colour(image: np.ndarray, mode: str) -> np.ndarray:
    import cv2
    if mode == "Greyscale":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif mode == "Black & White":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)
    return image  # Colour


def _pdf_image(image: np.ndarray, lossless: bool,
               quality: int) -> Image.Image | io.BytesIO:
    """*image* the way it goes into the PDF."""
    grey = image if image.ndim == 2 else image[..., 0]
    if ((grey == 0) | (grey == 255)).all() \
            and (image.ndim == 2 or (image == image[..., :1]).all()):
        # Pure black and white, as binarized pages are: one bit per pixel.
        # The PDF then holds it as a fax image (CCITT group 4), which is
        # exact and takes a small part of a JPEG's size.
        return Image.fromarray(grey).convert("1", dither=Image.Dither.NONE)
    pil = Image.fromarray(image)
    buf = io.BytesIO()
    if lossless:
        pil.save(buf, format="PNG", optimize=True)
    else:
        pil.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    return buf


def export_pdf(project: dict, settings: dict, output_path: Path) -> ExportResult:
    """Generate a PDF from the processed page images.

    Args:
        project:     The project dict (from dcc.Store / project.unshelve.json).
        settings:    PDF export settings sub-dict.
        output_path: Destination .pdf file path.
    """
    from store.cache import ImageCache, load_image
    from config import images_dir

    input_dir = Path(project["input_dir"])
    img_dir = images_dir(input_dir)
    cache = ImageCache(input_dir / ".unshelve")

    ml, mt, mr, mb = (float(settings.get(f"margin_{side}", 0))
                      for side in ("left", "top", "right", "bottom"))
    page_w_mm, page_h_mm = _get_page_dims(settings, project.get("pages", []),
                                          (ml, mt, mr, mb))
    usable_w = page_w_mm - ml - mr
    usable_h = page_h_mm - mt - mb
    if min(ml, mt, mr, mb) < 0 or usable_w <= 0 or usable_h <= 0:
        raise ValueError("The margins leave no room for the page.")
    colour_mode = settings.get("colour_mode", "Colour")
    lossless = bool(settings.get("lossless", False))
    quality = int(settings.get("jpeg_quality", 85))
    include_ocr = bool(settings.get("include_ocr_layer", False))

    pdf = FPDF(unit="mm", format=(page_w_mm, page_h_mm))
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(ml, mt, mr)
    pdf.set_creator("Unshelve")
    # The built-in fonts' own encoding: Latin-1 plus curly quotes and dashes
    pdf.core_fonts_encoding = "cp1252"

    details = project.get("export_settings", {}).get("epub", {})
    if details.get("title"):
        pdf.set_title(details["title"])
    if details.get("author"):
        pdf.set_author(details["author"])

    warnings: list[str] = []
    ocr_by_index: dict[int, dict] = {}
    unreadable: list[int] = []
    left_out = 0    # words the PDF's font has no letters for
    if include_ocr:
        texts = page_texts(project, cache)
        has_text, warning = text_warning(project, cache, texts)
        ocr_by_index = {page["index"]: ocr for page, ocr in texts if ocr}
        if warning:
            warnings.append(warning if has_text
                            else f"The PDF is not searchable. {warning}")

    # Accepted blanks become a clean white canvas at the book's final page
    # size, whatever their cache holds (the processed image of a blank page
    # predates its acceptance). Built once: it is the same for every blank.
    _blank_image: Optional[np.ndarray] = None

    for page in project.get("pages", []):
        filename = page["filename"]

        # Load processed image (fall back to raw)
        proc_path = cache.processed_path(filename)
        if page.get("is_blank"):
            if _blank_image is None:
                from pipeline.book.blank_pages import blank_canvas
                _blank_image = blank_canvas(project.get("pages", []))
            image = _blank_image
        elif proc_path.exists():
            image = cache.load_image(proc_path)
        else:
            try:
                image = load_image(img_dir / filename)
            except Exception:       # damaged, or no longer there
                unreadable.append(page["index"] + 1)
                continue

        image = _convert_colour(image, colour_mode)

        h_px, w_px = image.shape[:2]
        # Fit image into usable area maintaining aspect ratio
        fit_w = usable_w
        fit_h = fit_w * (h_px / w_px)
        if fit_h > usable_h:
            fit_h = usable_h
            fit_w = fit_h * (w_px / h_px)

        x_off = ml + (usable_w - fit_w) / 2
        y_off = mt + (usable_h - fit_h) / 2

        pdf.add_page()
        pdf.image(_pdf_image(image, lossless, quality),
                  x=x_off, y=y_off, w=fit_w, h=fit_h)

        ocr = ocr_by_index.get(page["index"])
        if ocr and proc_path.exists():
            left_out += _add_ocr_layer(pdf, ocr, image.shape,
                                       x_off, y_off, fit_w, fit_h)

    if left_out:
        warnings.append(f"{left_out} word(s) in other alphabets could not be "
                        f"made searchable.")

    if unreadable:
        if not pdf.page:
            raise ValueError("None of the pages could be read.")
        warnings.insert(0, f"{len(unreadable)} page(s) could not be read and "
                           f"were left out: "
                           f"{', '.join(map(str, unreadable))}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    return ExportResult(output_path, " ".join(warnings) or None)


# ── Searchable text layer ─────────────────────────────────────────────────────

_FONT = "Times"
# How far the font reaches above and below its baseline, per unit of size.
# PDF viewers highlight exactly this span.
_ASCENT, _DESCENT = 0.891, 0.216


def _add_ocr_layer(pdf: FPDF, ocr: dict, img_shape: tuple,
                   x_off: float, y_off: float, fit_w: float, fit_h: float) -> int:
    """Lay the page's words invisibly over their own print, so that searching,
    selecting and copying work on the scan. Returns how many words had to be
    left out."""
    h_px, w_px = img_shape[:2]
    sx, sy = fit_w / w_px, fit_h / h_px
    pdf.set_font(_FONT, size=10)
    pdf.text_mode = TextMode.INVISIBLE

    left_out = 0
    for text, x0, top, x1, bottom in _placed_words(pdf, ocr):
        width_mm = (x1 - x0) * sx
        size_mm = (bottom - top) * sy / (_ASCENT + _DESCENT)
        try:
            natural = _width_per_size(pdf, text) * size_mm
        except FPDFUnicodeEncodingException:
            left_out += 1
            continue
        if width_mm <= 0 or natural <= 0:
            continue
        pdf.set_font_size(size_mm * pdf.k)
        pdf.set_stretching(100 * width_mm / natural)
        # The trailing space keeps neighbouring words apart when copied
        pdf.text(x_off + x0 * sx, y_off + bottom * sy - _DESCENT * size_mm,
                 text + " ")

    # Both settings last until the end of the page in the PDF itself
    pdf.set_stretching(100)
    pdf.text_mode = TextMode.FILL
    return left_out


def _width_per_size(pdf: FPDF, text: str) -> float:
    """Width of *text* in the current font, per unit of font size."""
    return pdf.get_string_width(text) / pdf.font_size \
        * 100 / pdf.font_stretching


def _placed_words(pdf: FPDF, ocr: dict) -> Iterator[tuple]:
    """(text, left, top, right, bottom) of each word, in image pixels."""
    if not ocr.get("words"):
        for block in ocr.get("blocks") or []:
            yield from _wrapped_block(pdf, block)
        return
    for _, group in groupby(ocr["words"], key=lambda w: w["line"]):
        line = list(group)
        boxes = np.array([w["bbox"] for w in line], dtype=float)
        tops, bottoms = boxes[:, 1], boxes[:, 3]
        if len(line) > 2:
            # One smooth (perhaps sloping) band for the line. A word's own box
            # is lower without tall letters, and viewers take uneven
            # neighbours for separate lines, which breaks phrase searches.
            x = boxes[:, [0, 2]].mean(axis=1)
            height = np.median(bottoms - tops)
            slope, middle = np.polyfit(x, (tops + bottoms) / 2, 1)
            centre = slope * x + middle
            tops, bottoms = centre - height / 2, centre + height / 2
        for word, box, top, bottom in zip(line, boxes, tops, bottoms):
            yield searchable(word["text"]), box[0], top, box[2], bottom


def _wrapped_block(pdf: FPDF, block: dict) -> Iterator[tuple]:
    """Words of a paragraph known only by its outer box (Docling), placed by
    filling the box with evenly wrapped lines."""
    words = block["text"].split()
    x0, y0, x1, y1 = block["bbox"]
    if not words or x1 <= x0 or y1 <= y0:
        return
    space = _width_per_size(pdf, " ")
    widths = []
    for word in words:
        try:
            widths.append(_width_per_size(pdf, word))
        except FPDFUnicodeEncodingException:
            widths.append(0.5 * len(word))
    total = sum(widths) + space * (len(words) - 1)
    # n lines of size s fill the box when n * s * 1.2 = height, n * width = s * total
    n = max(1, round((total * (y1 - y0) / (1.2 * (x1 - x0))) ** 0.5))
    pitch = (y1 - y0) / n
    size = min(pitch / 1.2, n * (x1 - x0) / total)

    def wrap(size):
        x, row, places = 0.0, 0, []
        for width in widths:
            if x and x + width * size > x1 - x0:
                x, row = 0.0, row + 1
            places.append((x, row))
            x += (width + space) * size
        return places

    places = wrap(size)
    while places[-1][1] >= n:       # ragged line ends need a little more room
        size *= 0.95
        places = wrap(size)
    for word, width, (x, row) in zip(words, widths, places):
        top = y0 + row * pitch
        yield (word, x0 + x, top, min(x0 + x + width * size, x1),
               top + size * (_ASCENT + _DESCENT))
