"""Pydantic model for the project state (mirrors project.unshelve.json)."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

from store.files import replace_file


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


class Correction(BaseModel):
    """What one printed line says, where the text recognition misread it (see
    pipeline.book.corrections). With *text* equal to *read*, that the reading
    is right."""
    read: str
    text: str
    # Which of the page's printed lines, from 0, when the correction was made
    line: int = 0
    by: str = ""
    # Settled by the user, which no agent may change
    by_user: bool = False
    issue: Optional[int] = None         # the issue it is the answer to


class LineRole(BaseModel):
    """What one printed line of a page is in the book's text, where that was
    told wrongly (see pipeline.book.layout). The line is found again by its
    words, as for a Correction."""
    read: str
    line: int = 0
    role: str                           # one of pipeline.book.layout.ROLES


class PagePictures(BaseModel):
    """Which parts of a page are pictures, where that was told wrongly."""
    size: list[int]                     # of the finished page they belong to
    boxes: list[list[int]] = Field(default_factory=list)


class Chapter(BaseModel):
    """An entry in the list of chapters that was set by hand."""
    title: str
    page: str                           # its first page, by file name
    level: int = 1


class Shape(BaseModel):
    """How a page was turned and cropped when the user decided something about
    it, to tell whether that still holds for the page as it is now."""
    turned: float = 0.0                 # degrees, orientation and deskew
    crop_box: Optional[list[float]] = None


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
    reviewed_as: Optional[Shape] = None
    # The page as the crop was set on it by hand
    cropped_as: Optional[Shape] = None
    # Not part of the book: the second copy of a page, for example
    left_out: bool = False
    # As for an Issue, where the page is asked about for being in Review
    follow_up: Optional[str] = None
    corrections: list[Correction] = Field(default_factory=list)
    # For the EPUB: what was set by hand about its lines and pictures (None:
    # the pictures that are found)
    roles: list[LineRole] = Field(default_factory=list)
    pictures: Optional[PagePictures] = None
    # The code that last processed the page from its scan (see version.py);
    # edits made to the page since then don't change it.
    commit: Optional[str] = None


class CloseUp(BaseModel):
    """What a model read on a photo that the user took of a line (see
    agent.close_ups)."""
    file: str
    taken: float                        # the time of the file
    sure: str = ""                      # as a sentence
    why: str = ""
    settled: bool = True                # False: it could not be read


class Issue(BaseModel):
    """Something the user has to settle before the book is exported (see
    store.issues)."""
    id: int
    page: str                           # its file name
    kind: str                           # one of store.issues.KINDS
    saw: str                            # what is wrong, in the finder's words
    recommends: str = ""
    by: str = ""
    at: str = ""
    # open: waits for the user; agent: the user has left it to the agent, with
    # a note; settled
    state: str = "open"
    answer: str = ""                    # what was decided, as a sentence
    note: str = ""                      # what the user wrote about it
    settled_at: Optional[str] = None
    # The user wants to come back to it, with what they noted down (may be
    # empty). None: not flagged
    follow_up: Optional[str] = None
    # Kind "text": the printed line as the engine read it, which one it was,
    # and what it should say, if the finder can tell
    read: Optional[str] = None
    line: Optional[int] = None
    text: Optional[str] = None
    close_up: Optional[CloseUp] = None
    # Kind "missing scan": how many scans there were
    scans: Optional[int] = None


class Choice(BaseModel):
    """Who decided how a step works on this book, and why."""
    by: str = ""
    # In the web app or at the command line: no agent changes it unasked
    by_user: bool = False
    at: str = ""
    why: str = ""


class StageConfig(BaseModel):
    stage: str
    tool_name: str
    # The settings the tool works with on every page, by the names in its
    # parameter_schema (see pipeline.recipe); what is not here is as the tool
    # has it. The margin step also keeps the "book_design" here that a run found
    params: dict = Field(default_factory=dict)
    # Project-wide manual values (from the Settings panel) merged over the
    # tool's computed values on every page; empty = fully automatic.
    manual_params: dict = Field(default_factory=dict)
    enabled: bool = True
    # None: as unshelve does it for any book
    choice: Optional[Choice] = None


class Setup(BaseModel):
    """The steps were tried on sample pages before the whole book was
    processed. What came of it is in the stage_configs."""
    by: str = ""
    at: str = ""
    commit: Optional[str] = None
    why: str = ""                       # about the book as a whole
    pages: list[str] = Field(default_factory=list)      # the samples


class Fault(BaseModel):
    """What a step gets wrong on several pages, and no tool or setting cures:
    a defect of unshelve."""
    step: str
    saw: str
    pages: list[str] = Field(default_factory=list)
    by: str = ""
    at: str = ""
    commit: Optional[str] = None        # the code that had it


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
    embed_images: str = "Pictures"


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
    setup: Optional[Setup] = None
    faults: list[Fault] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    # The chapters as set by hand; None: as the book's contents page and its
    # pages show them (see pipeline.book.outline)
    outline: Optional[list[Chapter]] = None

    # ── Persistence ────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, path: Path) -> "Project":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def save(self, path: Path) -> None:
        replace_file(path, lambda temp: temp.write_text(
            self.model_dump_json(indent=2), encoding="utf-8"))

    def to_dict(self) -> dict:
        """Return a plain dict suitable for dcc.Store serialisation."""
        return json.loads(self.model_dump_json())

    @classmethod
    def from_dict(cls, data: dict) -> "Project":
        return cls.model_validate(data)
