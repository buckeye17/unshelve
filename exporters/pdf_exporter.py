"""PDF exporter using fpdf2 + Pillow."""
from __future__ import annotations
import io
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from fpdf import FPDF


_PAGE_SIZES_MM = {
    "A4": (210.0, 297.0),
    "Letter": (215.9, 279.4),
}


def _get_page_dims(settings: dict) -> tuple[float, float]:
    ps = settings.get("page_size", "A4")
    if ps == "Custom":
        return float(settings.get("custom_width_mm", 210)), float(settings.get("custom_height_mm", 297))
    if ps == "Detected":
        return _PAGE_SIZES_MM["A4"]  # fallback; caller overrides per-page if needed
    return _PAGE_SIZES_MM.get(ps, _PAGE_SIZES_MM["A4"])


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


def _image_to_bytes(image: np.ndarray, lossless: bool, quality: int) -> tuple[bytes, str]:
    pil = Image.fromarray(image)
    buf = io.BytesIO()
    if lossless:
        pil.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "PNG"
    else:
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        pil.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), "JPEG"


def export_pdf(project: dict, settings: dict, output_path: Path) -> None:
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

    page_w_mm, page_h_mm = _get_page_dims(settings)
    mt = float(settings.get("margin_top", 10))
    mb = float(settings.get("margin_bottom", 10))
    ml = float(settings.get("margin_left", 10))
    mr = float(settings.get("margin_right", 10))
    colour_mode = settings.get("colour_mode", "Colour")
    lossless = bool(settings.get("lossless", False))
    quality = int(settings.get("jpeg_quality", 85))
    include_ocr = bool(settings.get("include_ocr_layer", False))

    pdf = FPDF(unit="mm", format=(page_w_mm, page_h_mm))
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(ml, mt, mr)
    pdf.set_creator("Unshelve")

    if project.get("export_settings", {}).get("epub", {}).get("title"):
        pdf.set_title(project["export_settings"]["epub"]["title"])

    usable_w = page_w_mm - ml - mr
    usable_h = page_h_mm - mt - mb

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
            raw_path = img_dir / filename
            if not raw_path.exists():
                continue
            image = load_image(raw_path)

        image = _convert_colour(image, colour_mode)
        img_bytes, fmt = _image_to_bytes(image, lossless, quality)

        h_px, w_px = image.shape[:2]
        # Fit image into usable area maintaining aspect ratio
        scale = min(usable_w / w_px, usable_h / h_px) * (w_px / 1.0)  # mm per pixel
        scale = min(usable_w / (w_px / (w_px / usable_w)), usable_h / (h_px / (h_px / usable_h)))
        # Simpler: convert via ratio
        fit_w = usable_w
        fit_h = fit_w * (h_px / w_px)
        if fit_h > usable_h:
            fit_h = usable_h
            fit_w = fit_h * (w_px / h_px)

        x_off = ml + (usable_w - fit_w) / 2
        y_off = mt + (usable_h - fit_h) / 2

        pdf.add_page()
        buf = io.BytesIO(img_bytes)
        pdf.image(buf, x=x_off, y=y_off, w=fit_w, h=fit_h)

        # Invisible OCR text layer
        if include_ocr:
            ocr = cache.load_ocr(filename)
            if ocr and ocr.get("blocks"):
                _add_ocr_layer(pdf, ocr["blocks"], image.shape, x_off, y_off, fit_w, fit_h)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))


def _add_ocr_layer(pdf: FPDF, blocks: list[dict], img_shape: tuple,
                    x_off: float, y_off: float, fit_w: float, fit_h: float) -> None:
    """Overlay invisible text at each block's bounding box."""
    h_px, w_px = img_shape[:2]
    scale_x = fit_w / w_px
    scale_y = fit_h / h_px

    # We cannot render truly invisible text with fpdf2 alone;
    # instead set white text (matches page background when rendered over image)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", size=6)

    for block in blocks:
        bx0, by0, bx1, by1 = block["bbox"]
        mm_x = x_off + bx0 * scale_x
        mm_y = y_off + by0 * scale_y
        mm_w = (bx1 - bx0) * scale_x
        try:
            pdf.set_xy(mm_x, mm_y)
            pdf.cell(w=mm_w, h=2, text=block.get("text", ""), ln=False)
        except Exception:
            pass

    pdf.set_text_color(0, 0, 0)
