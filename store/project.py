"""Pydantic model for the project state (mirrors project.unshelve.json)."""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field


class TransformEntry(BaseModel):
    tool: Optional[str] = None
    params: dict = Field(default_factory=dict)
    confidence: Optional[float] = None
    # The values were set by hand (rather than computed)...
    manual_override: bool = False
    # ...by a book-wide value from the Settings panel, not on this page.
    from_settings: bool = False
    # The tool was chosen for this page only.
    tool_override: bool = False
    # False: the stage was switched off when the page was last processed, and
    # the entry only keeps this page's own choices for when it is back on.
    enabled: bool = True
    # The stage broke off with an error and left the page as it was.
    failed: bool = False


def store_entry(entry: dict) -> dict:
    """One stage's result in store format, from a ToolResult (key
    "tool_name") or an entry already in store format (key "tool")."""
    return {
        "tool": entry.get("tool") or entry.get("tool_name"),
        "params": entry.get("params") or {},
        "confidence": entry.get("confidence"),
        "manual_override": bool(entry.get("manual_override", False)),
        "from_settings": bool(entry.get("from_settings", False)),
        "tool_override": bool(entry.get("tool_override", False)),
        "enabled": bool(entry.get("enabled", True)),
        "failed": bool(entry.get("failed", False)) or any(
            w.startswith("ERROR:") for w in entry.get("warnings") or []),
    }


def store_transforms(transforms: dict | None) -> dict[str, dict]:
    """A page's whole transforms dict in store format."""
    return {stage: store_entry(entry)
            for stage, entry in (transforms or {}).items()
            if stage != "ocr" and isinstance(entry, dict)}


def page_overrides(transforms: dict | None) -> dict[str, dict]:
    """The entries that carry a choice made for this page alone (a manual
    value or its own tool), which reprocessing the book must respect."""
    return {
        stage: entry
        for stage, entry in store_transforms(transforms).items()
        if entry["tool_override"]
        or (entry["manual_override"] and not entry["from_settings"])
    }


class PageTransforms(BaseModel):
    orientation: Optional[TransformEntry] = None
    deskew:      Optional[TransformEntry] = None
    dewarp:      Optional[TransformEntry] = None
    crop:        Optional[TransformEntry] = None
    enhance:     Optional[TransformEntry] = None
    margin:      Optional[TransformEntry] = None
    scale:       Optional[TransformEntry] = None
    binarize:    Optional[TransformEntry] = None


class OcrEntry(BaseModel):
    tool: Optional[str] = None
    result_cache_file: Optional[str] = None


class PageNumberEntry(BaseModel):
    """Detected printed page number and its continuity-check status
    (verified | inferred | suspect | unknown)."""
    number: Optional[int] = None
    kind: Optional[str] = None            # "arabic" | "roman"
    confidence: Optional[float] = None
    status: str = "unknown"
    # Index of the other copy, for a page that was scanned twice
    duplicate_of: Optional[int] = None


class Page(BaseModel):
    index: int
    filename: str
    transforms: PageTransforms = Field(default_factory=PageTransforms)
    ocr: OcrEntry = Field(default_factory=OcrEntry)
    is_blank: bool = False
    # Automatic blank-page suggestion (book pass); the user accepts it into
    # is_blank or ignores it. None = not analysed yet.
    detected_blank: Optional[bool] = None
    blank_confidence: Optional[float] = None
    page_number: Optional[PageNumberEntry] = None
    # Reasons for review that the user has looked at and accepted. Another
    # reason turning up later still sends the page to Review.
    reviewed: list[str] = Field(default_factory=list)
    # The code that last processed the page from its scan (see version.py);
    # edits made to the page since then don't change it.
    commit: Optional[str] = None


class StageConfig(BaseModel):
    stage: str
    tool_name: str
    params: dict = Field(default_factory=dict)
    # Project-wide manual values (from the Settings panel) merged over the
    # tool's computed values on every page; empty = fully automatic.
    manual_params: dict = Field(default_factory=dict)
    enabled: bool = True


class PdfExportSettings(BaseModel):
    output_path: Optional[str] = None
    page_size: str = "Detected"
    margin_top: float = 0.0
    margin_bottom: float = 0.0
    margin_left: float = 0.0
    margin_right: float = 0.0
    symmetric_margins: bool = True
    colour_mode: str = "Colour"
    jpeg_quality: int = 85
    lossless: bool = False
    include_ocr_layer: bool = True
    custom_width_mm: float = 210.0
    custom_height_mm: float = 297.0


class TextExportSettings(BaseModel):
    output_dir: Optional[str] = None
    format: str = "Plain text"
    granularity: str = "Single file"


class EpubExportSettings(BaseModel):
    output_path: Optional[str] = None
    title: str = ""
    author: str = ""
    language: str = "en"
    isbn: str = ""
    cover_image: Optional[str] = None
    embed_images: str = "None"


class ExportSettings(BaseModel):
    pdf: PdfExportSettings = Field(default_factory=PdfExportSettings)
    text: TextExportSettings = Field(default_factory=TextExportSettings)
    epub: EpubExportSettings = Field(default_factory=EpubExportSettings)


class RunRecord(BaseModel):
    """When the book was last processed, and by which code (version.py).
    Pages can differ from it: each has the commit of its own."""
    at: str
    version: Optional[str] = None
    commit: Optional[str] = None


class Project(BaseModel):
    version: str = "1"
    input_dir: Optional[str] = None
    pages: list[Page] = Field(default_factory=list)
    stage_configs: list[StageConfig] = Field(default_factory=list)
    export_settings: ExportSettings = Field(default_factory=ExportSettings)
    processed: Optional[RunRecord] = None

    # ── Persistence ────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, path: Path) -> "Project":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def save(self, path: Path) -> None:
        """Replace the file in one step: a reader, or a crash halfway, never
        meets half a project."""
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(temp, path)
                return
            except PermissionError:     # Windows: someone is reading it
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def to_dict(self) -> dict:
        """Return a plain dict suitable for dcc.Store serialisation."""
        return json.loads(self.model_dump_json())

    @classmethod
    def from_dict(cls, data: dict) -> "Project":
        return cls.model_validate(data)
