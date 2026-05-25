"""Shared TypedDicts for the pipeline tool interface."""
from typing import TypedDict, Callable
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


class OcrResult(TypedDict):
    full_text: str
    blocks: list[TextBlock] | None   # None if tool does not provide location data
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
    parameter_schema: list[dict]      # JSON-schema-like form descriptors
    compute: Callable[[np.ndarray, dict], ToolResult]
    apply:   Callable[[np.ndarray, ToolResult], np.ndarray]
