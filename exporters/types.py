"""Shared TypedDicts for exporters."""
from pathlib import Path
from typing import NamedTuple, Optional, TypedDict


class ExportResult(NamedTuple):
    """What an exporter wrote (None: nothing) and what the user should know
    is missing from it."""
    path: Optional[Path]
    warning: Optional[str] = None


class ExportSettings(TypedDict, total=False):
    # PDF
    output_path: Optional[str]
    page_size: str
    margin_top: float
    margin_bottom: float
    margin_left: float
    margin_right: float
    symmetric_margins: bool
    colour_mode: str
    jpeg_quality: int
    lossless: bool
    include_ocr_layer: bool
    custom_width_mm: float
    custom_height_mm: float
    # Text
    output_dir: Optional[str]
    format: str
    granularity: str
    # EPUB
    title: str
    author: str
    language: str
    isbn: str
    cover_image: Optional[str]
    embed_images: str
