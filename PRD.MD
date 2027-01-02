# Unshelve — Product Requirements Document

**Version:** 0.4  
**Date:** 2026-12-29  
**Author:** buckeye17

---

## 1. Overview

**Unshelve** is a locally-run Plotly Dash web application that ingests a directory of scanned page images (photographs of book/document pages, flatbed scans, phone captures, etc.) and converts them into one or more polished output formats:

1. A clean, consistently-formatted **PDF**
2. **Text files** (plain text, Markdown, or HTML) — one file per document or split by chapter/section
3. An **EPUB** e-book

The application combines classical image-processing, deep-learning computer-vision models, and OCR pipelines. Every algorithmic step is modular — tools can be swapped or extended without touching unrelated code. An agent takes each book from scans to finished files and asks the user only what it can't settle; the user can see and take back whatever it did.

---

## 2. Goals & Non-Goals

### Goals
- Provide a clean, intuitive UI for non-technical users
- Automate the tedious parts of scan cleanup (deskew, crop, normalize brightness) and leave the checking to an agent, while users can repair any single page themselves
- Make the tool-chain fully pluggable.  That means new CV models or OCR engines can be added by dropping in a module.  It also means that any tools or algorithms used for correct raw images can be replaced.
- Support offline / air-gapped use; no required cloud dependencies
- Run on a standard developer laptop (CPU-only baseline, GPU optional)

### Non-Goals
- Cloud storage or multi-user accounts
- Real-time collaborative editing
- Support for non-image input formats (existing PDFs, Word docs) in v1
- Mobile browser support (desktop browser only)
- Cross-platform support in v1 (Windows-first; Docker-based cross-platform packaging is planned as a post-v1 effort)

---

## 3. Terminology

| Term | Meaning |
|------|---------|
| **Source image** | A raw image file from the input directory |
| **Page** | One source image = one logical page of a document |
| **Project** | A user-created workspace that points to one input directory |
| **Pipeline stage** | One discrete processing step (e.g., deskew, crop, OCR) |
| **Tool** | A specific implementation of a pipeline stage (e.g., "Docling OCR" vs "Tesseract OCR") |
| **Transform** | The set of parameters computed by a tool for a single page |
| **Preview** | A rendered thumbnail or full-size view of a page after transforms are applied |
| **Export** | Writing the final output file(s) to disk |

---

## 4. Assumptions About Input Images

1. All images in the directory represent pages of a **single document** (book, report, manual, etc.).
2. File names sort into correct page order lexicographically (e.g., `page_001.jpg`, `page_002.jpg`). The app will display the sorted order and allow manual reordering.
3. Supported input formats: JPEG, PNG, TIFF, BMP, WebP. HEIC/HEIF will be converted automatically via `pillow-heif`.
4. Images may be:
   - Rotated 0°, 90°, 180°, or 270° (camera orientation)
   - Slightly skewed (up to ~10°) from scanning
   - Photographed at an angle, causing keystoning/perspective distortion
   - Unevenly lit (shadows, gradients)
   - Containing page borders, fingers, bookmarks, or other unwanted artifacts
5. Pages are **predominantly text**, possibly with figures, tables, or illustrations.
6. A consistent physical page size (e.g., all pages are the same book trim size) is the norm; mixed page sizes are handled but not the primary target.
7. Images may be greyscale, colour, or a mix.

---

## 5. Platform & Packaging

### Target Platform
Windows 11 (x64), Python 3.11+. Linux/macOS compatibility is not a v1 requirement.  
Post-v1: the app will be Dockerized to enable cross-platform deployment without OS-level dependency wrangling.

### Virtual Environment — uv
The project uses **[uv](https://github.com/astral-sh/uv)** for virtual environment and dependency management.

- `pyproject.toml` is the single source of truth for dependencies
- `uv sync` installs the exact locked environment from `uv.lock`
- The app is launched via `uv run python app.py` (or a thin `run.bat` wrapper)
- No Conda, no `venv`, no `pip` directly

### Deep Learning Models — HuggingFace
All DL models are fetched from **HuggingFace Hub** and cached in the standard HF cache directory (`%USERPROFILE%\.cache\huggingface`). Models are **not** bundled with the repository. Each tool that uses a DL model documents its HuggingFace model ID in a `MODEL_ID` constant at the top of the tool file.

**Lazy loading:** Models are downloaded and loaded into memory **on demand** — never at app startup. A download is triggered only when the user explicitly requests work that requires the model: running a pipeline stage on a page, or requesting a processed preview that involves that tool. Each tool is responsible for fetching its own model inside its `compute()` function (or a `_load_model()` helper called lazily from `compute()`). Subsequent calls reuse the cached weights from disk without re-downloading. This keeps startup time fast and avoids downloading models the user never selects.

---

## 6. Application Architecture

```
unshelve/
├── app.py                   # Dash app entry point
├── cli.py                   # Command line (unshelve.bat)
├── mcp_server.py            # MCP server for coding agents
├── agent/                   # The agents' tools, shared by both, their guide, and unshelve's own agent
├── config.py                # App-wide constants & defaults
├── page_images.py           # The pictures of pages, at addresses of their own
├── assets/                  # app.css (the look), keyboard.js (keys, scale, dark and light), crop.js
├── components/              # What the screens are made of (functions only)
│   ├── shell.py             # The page around the screens
│   ├── ui.py                # Keys, sheets, the scale of pages, tables
│   ├── books.py             # First screen: all books
│   ├── questions.py         # One question at a time
│   ├── book.py              # One book: what was done to it, its files
│   ├── page.py              # One page and its repairs
│   └── settings.py
├── callbacks/               # What the keys do; one module for each screen
│   ├── acting.py            # Errors, notices, and drawing a screen anew
│   └── shell.py             # Which screen is shown; changes by others
├── pipeline/
│   ├── registry.py          # Tool registry — maps stage names to lists of ToolSpec dicts
│   ├── runner.py            # Executes the full pipeline for a page or batch
│   ├── recipe.py            # The tools and settings of a whole book: what can be chosen, and what is
│   ├── trial.py             # Tries tools and settings on a few pages, without saving anything
│   ├── stages/
│   │   ├── __init__.py
│   │   ├── tool_spec.py     # ToolSpec TypedDict, ToolResult TypedDict, OcrResult TypedDict
│   │   ├── orientation/     # Rotation detection tools
│   │   │   ├── exif_tool.py
│   │   │   └── cv_orientation_tool.py
│   │   ├── deskew/          # Skew correction tools
│   │   │   ├── hough_deskew.py
│   │   │   ├── projection_profile_deskew.py
│   │   │   └── dl_deskew.py
│   │   ├── dewarp/          # Perspective / page-curl correction
│   │   │   └── dnn_dewarp.py
│   │   ├── crop/            # Page boundary detection & cropping
│   │   │   ├── contour_crop.py
│   │   │   └── dl_crop.py
│   │   ├── enhance/         # Brightness, contrast, binarisation
│   │   │   ├── adaptive_threshold.py
│   │   │   └── clahe_enhance.py
│   │   ├── margin/          # Rebuild clean page margins around the crop
│   │   │   └── reconstruct_margins.py
│   │   ├── scale/           # Normalise resolution across pages
│   │   │   └── uniform_scale.py
│   │   └── ocr/             # Text extraction tools
│   │       ├── docling_tool.py
│   │       ├── tesseract_tool.py
│   │       ├── ppocr_tool.py
│   │       ├── curved_lines.py
│   │       └── easyocr_tool.py
├── exporters/
│   ├── types.py             # Shared TypedDicts: ExportSettings
│   ├── pdf_exporter.py
│   ├── text_exporter.py
│   └── epub_exporter.py
├── store/
│   ├── journal.py           # What agents changed, and why
│   ├── issues.py            # Problems that wait for the user, and corrected text
│   ├── questions.py         # The issues as the user is asked: alike ones together
│   ├── changes.py           # What was changed about a book, why, and taking it back
│   ├── project.py           # Project state Pydantic model (serialisable to JSON)
│   └── cache.py             # On-disk thumbnail & processed-image cache
└── tests/
```

### State Management
- The book on disk is the only state (`store/book.py`). Each screen reads it when it is shown, and each change is written at once
- Heavy image data lives on disk in a per-project `.unshelve/` cache directory inside the input folder
- Long-running pipeline tasks are executed in a background `ProcessPoolExecutor`; progress is reported through a `multiprocessing.Queue` to `runtime.py`, which the screens ask

---

## 7. UI Design

The agent does the work and the checking. The app shows how far it is, asks what only the user can
decide, and lets them look into everything. It is made for one user at a desktop computer, with the
keyboard or the mouse.

### 7.1 Visual Theme

An old typewriter, in black, white and gray: sheets that are typed on, and keys to press.

- **Dark, light, or as Windows is.** Dark is the default. The browser remembers the choice.
- **One color: ribbon red,** only for what needs the user: open questions, letters that differ, errors.
  On the picture of a print, the line that a question is about is marked as with a yellow highlighter, along
  the line where it slants.
- **Type:** Courier Prime for text, Special Elite for titles. Fields are lines to type on.
- **Buttons** look like keys and say on them what they do, as in "Mark as blank". The one that is suggested
  is filled, and Enter presses it. Small ones are beside a text or in a table.
- **Links** to another screen are underlined. Headings and marked words are neither framed nor underlined.
- **The scale** shows the pages of a book from left to right: where the questions are, what was
  changed, how far the work is, and which page is shown. A click on it opens that page.
- Colors and sizes are variables at the top of `assets/app.css`. Contrast of text is at least 4.5 to 1.

### 7.2 Screens

| Address | Screen | What is there |
|---|---|---|
| `/` | **Books** | Books with questions; the book being worked on, with what the agent does typed line by line; adding books with their price; finished books with their files |
| `/book/<n>/questions` | **Questions** | One at a time, the next one follows by itself. Alike ones are on one sheet and settled together, except those unticked. An answer can be taken back |
| `/book/<n>/follow-up` | **Follow-ups** | The questions flagged for follow-up, each with the user's note; `/<key>` behind it shows one of them, to be answered, or to take in a new scan of its page or a close-up of its line |
| `/book/<n>` | **Book** | Its files, title and author; a summary of what the agent did, then every change with its reason and "Undo"; the tools and settings it was processed with, why they were chosen, and faults the agent found; processing it again |
| `/book/<n>/page/<p>` | **Page** | The finished page, the scan or the text; what was changed on it; repairs; a note to the agent |
| `/settings` | **Settings** | How files are made; the most to spend in a month; version |

`<n>` is the number that `agent/shelf.py` gives a book. Books are on the shelf when they are on the
agent's list, or were opened by hand.

### 7.3 Questions

`store/questions.py` turns the open issues of a book into questions. These are asked together:

- corrections whose line is not on the page any more,
- stray bits of text that would be removed,
- the same change in several lines,
- pages the agent did not finish.

A question about a line is only about what is highlighted. In an index or a table each column has lines of its
own, and the question says so. Where columns were once read as one line and are now read apart, a correction
of the whole line is not needed any more, and nobody is asked about it (`is_read_apart`). The same goes for what was to be removed
and is gone, and for what the text says already (`done_already`). Such a question that is still open says that
nothing is left to correct, and why. Where unshelve can't tell, the question shows what the line should say, what
the text has now and the page, and asks whether something is missing.

One printed line is sometimes read as several that lie over each other (`same_print`). The question says so, and the
text that the user types for it takes the place of all the pieces that it covers.

"Flag for follow-up" puts a question aside, with a note if the user writes one, and the next one
follows. The flag is kept in the book (`follow_up` of an issue, or of a page in Review), and the question
stays open: the book is not exported before it is answered. When all others are answered, the flagged ones
are listed. "Process the new scans" (`agent/new_scans.py`) takes in every page that was scanned again:

- The new scans are in `rescans/`, beside the first ones (`jpgs/rescans/`), under the same names. They are
  used in place of the first scans, which stay (`config.scan_path`). The kind of image may differ.
- One whose name is of no page is added as a page, where its name belongs, and the user is told.
- A page with a new scan counts as not processed (`store.book.unprocessed_pages`), so that no book is made
  with the old one. It is processed without what was set by hand for the old scan, and its text is read again.
- For a book that is worked on in a copy, new scans are fetched from beside the original ones too. The newer
  one counts. Nothing is written there.
- A scan that was replaced in `jpgs/` itself is found too, for the pages that are flagged.

"Read the close-ups" (`agent/close_ups.py`) is for a line that is too small or blurred on the scan, or in a
language that the user doesn't know:

- The user photographs the line and saves the photo in `closeups/`, beside the scans, as
  `<page> line <number>`. It is fetched from beside the original scans like a new scan.
- The model for the pages in Review reads it together with the line on the scan. It says what the line is, how
  sure it is, and why, and whether a text that is quoted there, such as a Bible verse, agrees.
- That is the suggestion of the question from then on, with the photo above it. The user decides; the agent
  leaves such a line alone. What can't be made out is no suggestion.
- Each photo is read once, only when the button is pressed, and the button says about what it costs. The
  limit for a line is $0.15. The page itself stays as it is.

The app gives the names for new scans, missing pages and close-ups, each with a button to copy it. They are
without the ending, which may differ and which Windows may hide.

"Look at each one" takes a group apart. For books that no agent looks after, pages in Review are asked
about too.

### 7.4 Repairs

For what a person sees and does faster than an agent: drawing the crop, straightening, turning, marking
a page as blank, leaving it out, and undoing all that. Choosing tools and their values for a book is for
agents and the command line; the web app shows which were used.

### 7.5 Keyboard

A control with `data-key` is pressed by that key (`assets/keyboard.js`), and a field is gone to. Resting the mouse
on a button tells its key; the letter is not on the button. In a field the keyboard types:
Enter presses what the field names in `data-enter`, Shift+Enter starts a new line, Esc leaves the field.
With Ctrl, Alt or the Windows key nothing is pressed.

---

## 8. Screens & Callbacks

- **One callback draws the screens.** `callbacks/shell.py: cb_screen` draws the screen of the address
  from what is on disk. Other callbacks carry out a change through `store/`, `pipeline/edits.py` or
  `agent/`, and then set the store `refresh`, which draws the screen anew.
- **Changes by others** (an agent, the command line, another process) are looked for every 3 seconds
  (`WATCH_MS`). The book screen is drawn anew when its state has changed; on the first screen only the
  parts that changed, so that nothing typed is lost. Questions and pages are left alone while the user is
  on them.
- **Keys that are not always there** have pattern-matching ids: a callback with a plain id that is missing
  from the screen is an error in Dash.
- **Little is kept in the browser:** which questions were taken apart, which view of a page is
  shown, and a crop being drawn.
- **Pictures** have addresses of their own (`page_images.py`) with a stamp that changes with the
  picture, so the browser keeps them for as long as they are right.
- **Errors that are for the user** are listed in `callbacks/acting.py: EXPECTED`; their text is shown.
- **Processing and exports** run in the background (`runtime.py`), the agent in a process of its own
  (`agent/queue_worker.py`).

---

## 9. Backend Pipeline — Detailed Specification

### 9.1 Tool Specification

The pipeline is implemented without inheritance hierarchies. Every tool is a plain Python module that exports a single module-level `TOOL` dict conforming to the `ToolSpec` TypedDict defined in `pipeline/stages/tool_spec.py`.

```python
# pipeline/stages/tool_spec.py
from typing import TypedDict, Callable
import numpy as np

class ToolSpec(TypedDict):
    stage: str            # e.g. "deskew"
    name: str             # e.g. "hough_deskew"
    display_name: str     # e.g. "Hough Transform Deskew"
    parameter_schema: list[dict]  # JSON-schema-like form descriptors
    compute: Callable[["np.ndarray", dict], "ToolResult"]
    apply:   Callable[["np.ndarray", "ToolResult"], "np.ndarray"]

class ToolResult(TypedDict):
    stage: str
    tool_name: str
    params: dict           # Computed (or manually overridden) transform parameters
    confidence: float | None  # 0.0–1.0 if the tool can self-report; None otherwise
    warnings: list[str]

class StageConfig(TypedDict):
    stage: str
    tool_name: str
    params: dict
    enabled: bool
```

**`compute(image, params) -> ToolResult`** — Compute the transform for a single page image. Must NOT mutate the input image. Returns a `ToolResult` containing the transform parameters and confidence.

**`apply(image, result) -> np.ndarray`** — Apply a previously-computed `ToolResult` to an image. Kept separate from `compute()` to allow manual parameter override without re-running the algorithm.

**Example tool module:**

```python
# pipeline/stages/deskew/hough_deskew.py
from pipeline.stages.tool_spec import ToolSpec, ToolResult
import numpy as np

PARAMETER_SCHEMA = [...]

def compute(image: np.ndarray, params: dict) -> ToolResult:
    ...
    return ToolResult(stage="deskew", tool_name="hough_deskew",
                      params={"skew_angle_degrees": angle},
                      confidence=score, warnings=[])

def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    ...

TOOL: ToolSpec = {
    "stage": "deskew",
    "name": "hough_deskew",
    "display_name": "Hough Transform Deskew",
    "parameter_schema": PARAMETER_SCHEMA,
    "compute": compute,
    "apply": apply,
}
```

**Lazy model loading** (DL tools only) uses a module-level cache variable — no instance state required:

```python
# pipeline/stages/orientation/cv_orientation_tool.py
MODEL_ID = "some-hf-org/doc-orientation-mobilenet"
_model = None  # module-level lazy cache; each worker process initialises independently

def _load_model():
    global _model
    if _model is None:
        # download / load from HuggingFace cache
        ...
    return _model

def compute(image: np.ndarray, params: dict) -> ToolResult:
    model = _load_model()
    ...
```

> **Why module-level cache works here:** `process_all` uses `ProcessPoolExecutor`; each worker process imports the module fresh and maintains its own `_model` singleton. This is identical in behaviour to an instance-variable approach without requiring a class.

> **Note on confidence:** Not all tools produce a meaningful confidence score — classical tools (CLAHE, uniform scale) have none; some OCR tools (especially VLM-based ones) do not expose per-page scores. The UI treats `None` confidence as "unknown" and does not render a confidence chip for those pages/stages. The threshold for EPUB image fallback (§10.3) is TBD pending OCR tool evaluation.

### 9.2 Tool Registry

`pipeline/registry.py` exposes a single dict-of-lists populated at startup by scanning the `stages/` package:

```python
REGISTRY: dict[str, list[ToolSpec]] = {
    "orientation": [...],
    "deskew":      [...],
    ...
}
```

The registry scans each `stages/<stage>/` sub-package, imports every `.py` module that is not `__init__.py` or `tool_spec.py`, and collects the module-level `TOOL` attribute. If a module lacks a `TOOL` attribute or its keys do not match `ToolSpec`, the registry raises a descriptive `ValueError` at startup.

Adding a new tool requires only: create a new `.py` file in the appropriate `stages/<stage>/` directory, define `compute()` and `apply()` functions, and set `TOOL: ToolSpec = {...}`. The registry discovers it automatically.

### 9.3 Pipeline Runner

`pipeline/runner.py` provides:

```python
def process_page(
    page_index: int,
    image: np.ndarray,
    stage_configs: list[StageConfig],  # ordered list of StageConfig dicts
    cache_dir: Path,
) -> list[ToolResult]: ...

def process_all(
    project: dict,
    stage_configs: list[StageConfig],
    progress_queue: multiprocessing.Queue,
) -> None: ...
```

- Results are cached as JSON sidecar files (e.g., `.unshelve/page_003_transforms.json`) so re-runs skip unchanged pages
- `process_all` runs in a `concurrent.futures.ProcessPoolExecutor`; workers post progress and results to `progress_queue`
- If a tool raises an exception, that page's stage is marked as errored and the pipeline continues with remaining pages

### 9.4 Stage: Orientation

**Purpose:** Correct coarse rotation (multiples of 90°).

| Tool | Method |
|------|--------|
| `exif_tool` | Reads EXIF `Orientation` tag; zero-cost, zero-confidence if tag absent |
| `cv_orientation_tool` | Uses a lightweight CNN (e.g., MobileNetV2 fine-tuned on document orientation) to predict 0/90/180/270 |

**Output parameter:** `rotation_degrees` ∈ {0, 90, 180, 270}

### 9.5 Stage: Deskew

**Purpose:** Correct slight angular skew (< ~15°).

| Tool | Method |
|------|--------|
| `hough_deskew` | Probabilistic Hough line transform finds the text-line angle to the nearest degree; row profiles of the text then refine it to 0.05°, part by part of the page, where the lines are clear enough |
| `projection_profile_deskew` | Horizontal projection profile method: binarises the image, sweeps a range of candidate angles, and selects the angle that maximises the variance of the row-sum projection (peaked, well-separated peaks indicate correct alignment); fast, fully classical, no model required |
| `dl_deskew` | Regression model (e.g., DocUNet variant) predicting continuous skew angle |

**Output parameter:** `skew_angle_degrees` (float)

### 9.6 Stage: Dewarp

**Purpose:** Correct perspective distortion (trapezoidal keystone) and page curl.

| Tool | Method |
|------|--------|
| `dnn_dewarp` | Page boundary detection via Mask R-CNN or similar; four-point perspective transform. Falls back to identity if no clear boundary found. |

**Output parameters:** `corners` (list of 4 (x, y) points in source image), `target_aspect_ratio`

### 9.7 Stage: Crop

**Purpose:** Remove non-page area (desk surface, scanner lid, dark borders).

| Tool | Method |
|------|--------|
| `contour_crop` | Largest-contour + convex hull approach on a Canny edge map |
| `dl_crop` | Semantic segmentation model identifying page region |

**Output parameters:** `crop_box` (left, top, right, bottom in pixels after previous transforms)

### 9.8 Stage: Enhance

**Purpose:** Normalise illumination, increase contrast, optionally binarise.

| Tool | Method |
|------|--------|
| `clahe_enhance` | CLAHE (Contrast Limited Adaptive Histogram Equalisation) in LAB colour space |
| `adaptive_threshold` | Sauvola or Niblack adaptive binarisation for clean black-on-white output |
| `dl_enhance` | U-Net based illumination correction (e.g., DocEnhancer) |

**Output parameters:** `method`, `clip_limit`, `tile_grid_size`, `block_size`, `k` (binarisation constant)

### 9.9 Stage: Margin

**Purpose:** Re-introduce clean, synthetic page margins around the tightly-cropped text so every page of a document comes out with consistent, artefact-free margins.

| Tool | Method |
|------|--------|
| `reconstruct_margins` | Pads the cropped text block onto a paper-coloured canvas the size of the physical page (the crop stage's detected `page_box`). The text keeps its original placement on the page: full pages get near-identical margins, short pages stay floated to the top/centre/bottom exactly as the original did, and pages that omit a running header or footer keep the correspondingly larger margin. Horizontal placement defaults to centred (binding offsets are discarded). Sides where the paper was clipped by the scan mirror the opposite margin; without any paper geometry (a different crop tool selected) a uniform fallback margin is used. |

**Output parameters:** `pad_px` (left, top, right, bottom padding in pixels), `fill_rgb` (sampled paper colour)

### 9.10 Stage: Scale

**Purpose:** Ensure all pages land at the same physical dimensions and DPI so the PDF has consistent page sizes.

| Tool | Method |
|------|--------|
| `uniform_scale` | Computes median page size across all processed pages; scales outliers to match. Target DPI configurable (default 300). |

**Output parameters:** `scale_factor`, `target_width_px`, `target_height_px`

### 9.11 Stage: OCR

**Purpose:** Extract text and structural information (headings, paragraphs, tables, figures) from each page.

| Tool | Method | Block locations | Rich structure (Markdown/HTML) |
|------|--------|:-:|:-:|
| `docling_tool` | IBM Docling — layout analysis + text extraction; produces rich structured output including reading order, heading levels, tables | Yes | Yes (native) |
| `tesseract_tool` | Tesseract 5 (LSTM engine) via `pytesseract`; produces hOCR with per-word bounding boxes | Yes (hOCR) | No — plain text only |
| `ppocr_tool` | PP-OCRv6 (PaddleOCR's models, run on PyTorch by RapidOCR) — the default; most accurate on the sample books; per-word bounding boxes, fitted to the print afterwards; lines it can't read because the paper curved are read again in strips of the page (`curved_lines.py`) | Yes | No — plain text only |
| `easyocr_tool` | EasyOCR — good multilingual support; returns per-region bounding boxes and text strings | Yes | No — plain text only |

**Capability notes:**
- **Block locations** — whether the tool returns per-block/per-word bounding boxes. Required for the PDF invisible text layer feature; without locations, OCR text cannot be positioned correctly in the PDF.
- **Rich structure** — whether the tool natively produces document-structure information (heading levels, tables, figure captions). Only Docling provides this. Tools without rich structure can only produce plain text output; Markdown and HTML output formats are unavailable when such tools are selected.

**OCR output TypedDicts** (defined in `pipeline/stages/tool_spec.py`):

```python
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
    confidence: float | None         # None for tools that do not expose this
```

---

## 10. Exporters — Detailed Specification

Each exporter is a standalone module exporting a single function. No base class or shared inheritance is used. Shared types live in `exporters/types.py`.

### 10.1 PDF Exporter

**Module:** `exporters/pdf_exporter.py`  
**Function:** `export_pdf(project: dict, settings: ExportSettings, output_path: Path) -> None`  
**Libraries:** `fpdf2` for layout; `Pillow` for image resizing/compression; optionally `pypdf` for attaching an invisible text layer.

**Process:**
1. For each page (in order), retrieve the fully-processed image from cache
2. Apply the Scale stage result to produce the final pixel dimensions
3. Convert colour mode as requested
4. Compress to JPEG (at user-specified quality) or PNG
5. Add page to PDF at requested physical size with requested margins
6. If "Include OCR text layer" is enabled and `OcrResult.blocks` is not `None`: overlay invisible (white, 0-opacity) text elements at the bounding-box positions recorded in `OcrResult.blocks`, enabling PDF text search and copy-paste. If the selected OCR tool does not provide location data (`blocks` is `None`), this step is skipped and the option is greyed out in the UI.
7. Set PDF metadata: Title, Author, CreationDate, Producer = "Unshelve"

### 10.2 Text Exporter

**Module:** `exporters/text_exporter.py`  
**Function:** `export_text(project: dict, settings: ExportSettings, output_dir: Path) -> None`  
**Libraries:** Pure Python string manipulation; `html` stdlib for HTML escaping.

**OCR tool capability constraint:** The available output formats depend on the OCR tool selected:

| OCR tool | Plain text | Markdown | HTML |
|----------|:-:|:-:|:-:|
| Docling | Yes | Yes | Yes |
| Tesseract | Yes | No | No |
| PP-OCRv6 | Yes | No | No |
| EasyOCR | Yes | No | No |

**Process:**
1. Collect `OcrResult` for all pages (run OCR if not already cached)
2. If the OCR tool is Docling and output format is Markdown or HTML: use `OcrResult.structured_markup` directly (Docling produces this natively). Map block types to markup as a fallback if `structured_markup` is absent:
   - `heading_1` → `# …` / `<h1>`
   - `heading_2` → `## …` / `<h2>`
   - `paragraph` → plain text / `<p>`
   - `table` → Markdown GFM table / `<table>`
   - `figure_caption` → *italicised* / `<figcaption>`
3. If the OCR tool does not provide rich structure (`structured_markup` is `None`): output plain text only regardless of the format selector; the Markdown and HTML options are disabled in the UI before export is attempted.
4. Manual chapter/section splitting *(automatic chapter/section splitting deferred to backlog)*
5. Write one or more output file(s). If no chapter/section divisions are specified use: `<project_name>.txt|md|html`; else use `<project_name>_chapter<CC>.txt|md|html` where `CC` is a left-padded integer.

### 10.3 EPUB Exporter

**Module:** `exporters/epub_exporter.py`  
**Function:** `export_epub(project: dict, settings: ExportSettings, output_path: Path) -> None`  
**Library:** `ebooklib`

**Capabilities leveraged:**
- EPUB 3 supports HTML5 content documents, so rich markup (headings, tables, figures) maps cleanly
- Embedded CSS for typography (font size, line height, margins)
- Embedded cover image
- Table of contents with parts, chapters and sections (`toc.ncx` + `nav.xhtml`), and a list of the printed pages
- Footnotes that reading apps show in place (`epub:type="noteref"` and `"footnote"`)
- Metadata: dc:title, dc:creator, dc:language, dc:identifier (ISBN if supplied), accessibility metadata

**Process:**
1. `pipeline/book/layout.py`: tell what each printed line is (text, heading, quotation, footnote, running header, picture) and find each footnote's mark in the text
2. `pipeline/book/outline.py`: find the chapters from the contents page, or from the look of the pages when there is none
3. `pipeline/book/blocks.py`: make paragraphs, joined across pages, with split words put together and running headers left out
4. Write one file per chapter, crop the pictures from the processed pages, and link footnotes and the printed contents
5. If "An image of every page": put the image of each page before its text
6. Name in the warning what did not work out: footnotes without a mark, chapters whose page was not found

What was set by hand wins: `outline`, and `roles` and `pictures` of a page, in the project file. Text from an OCR tool that gives no place for each line (Docling) goes in page by page as the tool formats it.

---

## 11. Project State Schema

Serialised to `project.unshelve.json` in the input directory. `store/project.py` uses a Pydantic model for validation and serialisation; application code interacts with it via `Project.model_validate(data)` and `project.model_dump()` — no subclassing required.

```json
{
  "version": "1",
  "input_dir": "/abs/path/to/images",
  "pages": [
    {
      "index": 0,
      "filename": "img_001.jpg",
      "transforms": {
        "orientation": { "tool": "cv_orientation_tool", "params": { "rotation_degrees": 90 }, "confidence": 0.97, "manual_override": false },
        "deskew":      { "tool": "hough_deskew",        "params": { "skew_angle_degrees": -1.2 }, "confidence": 0.88, "manual_override": false },
        "dewarp":      { "enabled": false },
        "crop":        { "tool": "contour_crop",        "params": { "crop_box": [42, 38, 1958, 2642] }, "confidence": 0.92, "manual_override": true },
        "enhance":     { "tool": "clahe_enhance",       "params": { "clip_limit": 2.0, "tile_grid_size": 8 }, "confidence": null, "manual_override": false },
        "scale":       { "tool": "uniform_scale",       "params": { "scale_factor": 1.12, "target_width_px": 2480, "target_height_px": 3508 }, "confidence": null, "manual_override": false }
      },
      "ocr": { "tool": "docling_tool", "result_cache_file": ".unshelve/page_001_ocr.json" }
    }
  ],
  "stage_configs": [ ... ],
  "export_settings": {
    "pdf": { ... },
    "text": { ... },
    "epub": { ... }
  }
}
```

---

## 12. Dependencies

> Environment managed with **uv**. Run `uv sync` to install. See `pyproject.toml` for pinned versions.  Some dependencies will vary depending on whether the user has a CUDA GPU.

| Package | Purpose |
|---------|---------|
| `dash`, `dash-mantine-components`, `dash-iconify` | UI framework |
| `Pillow` | Core image I/O and manipulation |
| `pillow-heif` | HEIC/HEIF input support |
| `opencv-python-headless` | Classical CV (Hough, CLAHE, contours) |
| `numpy` | Array operations |
| `scikit-image` | Deskew, Sauvola binarisation |
| `torch`, `torchvision` | DL model inference (orientation CNN, dewarp) |
| `huggingface_hub` | On-demand model download & caching from HuggingFace Hub |
| `docling` | Primary OCR + layout analysis |
| `pytesseract` | Tesseract OCR backend |
| `rapidocr` | Runs PP-OCRv6, the default OCR engine |
| `easyocr` | Page-number and blank-page detection; multilingual OCR alternative |
| `fpdf2` | PDF generation |
| `pypdf` | Attach invisible OCR text layer to PDF |
| `ebooklib` | EPUB generation |
| `pydantic` | Project state schema validation |

---

## 13. Out-of-Scope for v1 (see BACKLOG.md)

Items removed from v1 scope are tracked in [BACKLOG.md](BACKLOG.md). Summary:

- Splitting text exports into chapters (the EPUB has them, see §10.3)
- Spine-shadow removal for bound books
- Handwriting recognition
- Right-to-left / vertical text layout (Arabic, Chinese, Japanese)
- Diff view between two export versions
- Docker / cross-platform packaging
