"""Shared TypedDicts for the pipeline tool interface."""
from typing import TypedDict, Callable, NotRequired
import numpy as np


class ToolResult(TypedDict):
    stage: str
    tool_name: str
    params: dict            # Computed (or manually overridden) transform parameters
    confidence: float | None  # 0.0–1.0; None if tool cannot self-report
    warnings: list[str]


class TextBlock(TypedDict):
    bbox: tuple[int, int, int, int]  # left, top, right, bottom
    text: str
    block_type: str   # "paragraph" | "heading_1" | "heading_2" | "table" | "figure_caption"
    reading_order: int


class Word(TypedDict):
    bbox: tuple[int, int, int, int]  # left, top, right, bottom
    text: str
    line: int         # words of one printed line share a number


class OcrUnavailable(RuntimeError):
    """The OCR engine cannot run on this computer at all, so trying the next
    page is pointless. The message is shown to the user."""


class OcrResult(TypedDict):
    full_text: str
    blocks: list[TextBlock] | None   # None if tool does not provide location data
    words: list[Word] | None         # In reading order; None if not provided
    structured_markup: str | None    # Markdown or HTML (Docling only); None otherwise
    language_detected: str
    confidence: float | None


class StageConfig(TypedDict):
    stage: str
    tool_name: str
    params: dict
    enabled: bool


class ToolSpec(TypedDict):
    stage: str
    name: str
    display_name: str
    # What the tool is good for, for whoever chooses one for a whole book. A tool
    # without it is not for whole books: a stand-in, or made for single pages
    about: NotRequired[str]
    # JSON-schema-like form descriptors. Those with "about" can be set for a
    # whole book (pipeline.recipe); the others do too little to be worth it
    parameter_schema: list[dict]
    compute: Callable[[np.ndarray, dict], ToolResult]
    apply:   Callable[[np.ndarray, ToolResult], np.ndarray]
    # OCR stage only: reads the finished page. Raises on failure, because
    # whatever it returns is exported as the page's text.
    run_ocr: NotRequired[Callable[[np.ndarray, dict], OcrResult]]
