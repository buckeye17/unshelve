# Unshelve — Product Requirements Document

**Version:** 0.3  
**Date:** 2026-05-25  
**Author:** buckeye17

---

## 1. Overview

**Unshelve** is a locally-run Plotly Dash web application that ingests a directory of scanned page images (photographs of book/document pages, flatbed scans, phone captures, etc.) and converts them into one or more polished output formats:

1. A clean, consistently-formatted **PDF**
2. **Text files** (plain text, Markdown, or HTML) — one file per document or split by chapter/section
3. An **EPUB** e-book

The application combines classical image-processing, deep-learning computer-vision models, and OCR pipelines. Every algorithmic step is modular — tools can be swapped or extended without touching unrelated code. The user retains full manual control over any automated decision before exporting.

---

## 2. Goals & Non-Goals

### Goals
- Provide a clean, intuitive UI for non-technical users
- Automate the tedious parts of scan cleanup (deskew, crop, normalize brightness) while letting users override the processing parameters for any single page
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
├── assets/                  # CSS, fonts, static images
├── components/              # Reusable Dash UI components (all functions)
│   ├── page_strip.py        # Horizontal filmstrip of page thumbnails
│   ├── editor_panel.py      # Single-page editing view
│   ├── pipeline_panel.py    # Per-stage tool selector + parameters
│   ├── issues_panel.py      # List of issues, and the panel to settle one
│   ├── queue_panel.py       # The window of the queue
│   └── export_panel.py      # Output format options & export button
├── callbacks/               # All Dash callback registrations
│   ├── project_callbacks.py # Load, save, init
│   ├── page_callbacks.py    # Page selection, navigation, reorder, page-ops
│   ├── editor_callbacks.py  # View mode, zoom, render editor
│   ├── pipeline_callbacks.py# Stage config, run-page, run-all, step-through
│   ├── poll_callbacks.py    # dcc.Interval polling for pipeline & export
│   ├── export_callbacks.py  # Export trigger, export poll
│   ├── issue_callbacks.py   # Settling issues, undoing corrections, leaving pages out
│   └── watch_callbacks.py   # Changes made outside the app, outdated code
├── pipeline/
│   ├── registry.py          # Tool registry — maps stage names to lists of ToolSpec dicts
│   ├── runner.py            # Executes the full pipeline for a page or batch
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
│   │       └── easyocr_tool.py
├── exporters/
│   ├── types.py             # Shared TypedDicts: ExportSettings
│   ├── pdf_exporter.py
│   ├── text_exporter.py
│   └── epub_exporter.py
├── store/
│   ├── journal.py           # What agents changed, and why
│   ├── issues.py            # Problems that wait for the user, and corrected text
│   ├── project.py           # Project state Pydantic model (serialisable to JSON)
│   └── cache.py             # On-disk thumbnail & processed-image cache
└── tests/
```

### State Management
- Dash's `dcc.Store` components hold serialised project state client-side (JSON) — see §8 for the full store layout
- Heavy image data lives on disk in a per-project `.unshelve/` cache directory inside the input folder
- Long-running pipeline tasks are executed in a background `ProcessPoolExecutor`; progress is reported via a `dcc.Interval`-polled `multiprocessing.Queue` — see §8.3 for the handshake pattern

---

## 7. UI Design

### 7.1 Visual Theme

The UI uses a **warm sepia/amber monochromatic palette** with a typewriter aesthetic:

| Element | Value |
|---------|-------|
| Body background | `#0c0a07` (near-black parchment) |
| Surface | `#100e0a` / `#1c1a12` |
| Border | `#22200f` / `#332e20` |
| Primary text | `#ede5d0` (aged cream) |
| Muted text | `#8a7d68` |
| Accent | `#a07850` (amber gold) |
| Success/done color | `#86efac` |
| Warning | `#fbbf24` |
| Error | `#f87171` |
| Body font | **Courier Prime** (monospace, screen-optimised) |
| Heading/label font | **Special Elite** (worn typewriter stamp) |

Status colors (red / yellow / green) are intentionally preserved as non-monochromatic to ensure they remain readable as semantic indicators.

### 7.2 Layout

The app uses a **three-column layout**:

```
┌────────────────────────────────────────────────────────────────────┐
│  [Unshelve]   Project: /path/to/images   [Open…]  [Save]  [Export] │  ← Top nav bar
├──────────────┬──────────────────────────────────┬──────────────────┤
│              │                                  │                  │
│  PAGE STRIP  │       EDITOR / PREVIEW           │  PIPELINE PANEL  │
│  (scrollable │                                  │  (step-through   │
│   thumbnail  │   Processed view by default      │   runner at top, │
│   column)    │                                  │   stage accordion│
│  [page 1]    │   ┌─────────────────────────┐   │  below)          │
│  [page 2] ◄  │   │                         │   │                  │
│  [page 3]    │   │   processed page image  │   │  ● Step-through  │
│  [page 4]    │   │                         │   │  ● Orientation ✓ │
│  ...         │   └─────────────────────────┘   │  ● Deskew ✓      │
│              │                                  │  ● Dewarp ✓      │
│              │   [◄ Prev]   3 / 47   [Next ►]  │  ● Crop ✓        │
│              │   [Raw | Processed | Diff]        │  ● Enhance ✓     │
│              │   [↺ Reset page] [⇉ Apply all]   │  ● Scale ✓       │
│              │                                  │  ● OCR ✓         │
├──────────────┴──────────────────────────────────┴──────────────────┤
│  STATUS BAR:  Pipeline: idle   |   Cache: 12/47 processed   OCR: Docling │
└────────────────────────────────────────────────────────────────────┘
```

### 7.3 Top Navigation Bar

| Control | Behaviour |
|---------|-----------|
| **Open…** | Opens a text input dialog to set the input directory path |
| **Save** | Only confirms: every change is written to `project.unshelve.json` as it is made (`store/book.py`) |
| **Export ↗** | Opens the Export Modal |

### 7.4 Page Strip (Left Column)

- Vertical scrollable list of thumbnail cards
- Each card shows: SVG-rendered thumbnail (processed if available, otherwise raw), page number, status dot
- Status colors: done (success green) · processing (accent amber, spinner) · warning (yellow) · error (red) · pending (muted)
- Clicking a card selects that page
- Cards are **drag-and-drop reorderable**
- Right-click context menu: `Remove page`, `Insert blank before`, `Insert blank after`, `Duplicate page`
- Selected card has an amber border; drag-target shows same

### 7.5 Editor / Preview (Centre Column)

- Displays the currently selected page
- **Default view: Processed** — every page opens showing the final pipeline result
- **View toggle**: Raw | Processed | Diff (pixel-level difference overlay)
- **Step-through badge**: when the pipeline step-through runner is active, a badge replaces the active toggle button showing "After: [stage]" (blue) or "Viewing: raw" (grey)
- **Zoom controls**: Fit | 100% | +/−
- **Crop handles toggle**: shows/hides draggable corner/edge handles over the image
- **Reset page** / **Apply to all** buttons in bottom bar
- Prev/Next navigation with page counter

### 7.6 Pipeline Panel (Right Column)

#### Step-through Runner (top of panel)

A persistent section above the accordion that lets the user inspect the pipeline step-by-step on the **current page**:

- **Pipeline track**: numbered nodes for each enabled stage — green (done), amber/current, dim (pending). Starts fully green (all done) by default, consistent with the processed default view.
- **↺ Reset** button: clears the track back to step 0 and switches the editor to raw view
- **▶ Run [Stage]** button: runs one stage at a time, advancing the track and auto-switching the editor to show the intermediate result with a "After: [stage]" badge
- When all stages complete, shows "✓ All stages complete" and a "Run again" option

#### Stage Accordion

Displayed below the step-through runner, top-to-bottom in execution order:

1. **Orientation** — detect and correct 90°/180°/270° rotation
2. **Deskew** — correct slight angular skew
3. **Dewarp** — correct perspective distortion / page curl
4. **Crop** — detect and trim page boundary
5. **Enhance** — brightness/contrast normalisation, optional binarisation
6. **Margins** — rebuild clean, uniform page margins around the cropped text
7. **Scale** — normalise all pages to a consistent DPI / physical size
8. **OCR** *(only relevant for text/EPUB exports; can be skipped for PDF-only)*

Each stage row contains:

- **ℹ icon** with hover tooltip describing the stage purpose and tool caveats
- **Enable/Disable toggle** (amber when on)
- **Chevron** expand/collapse
- **Confidence chip** (colour-coded %)

When expanded:

- **Tool selector** dropdown
- **Tool parameters** — sliders and selects rendered from the tool's parameter schema
- **Run page** / **Run all** buttons

**Accordion + step-through interaction:** when the step-through runner is active, the accordion of the last completed stage opens automatically (blue left-border highlight); all other sections collapse. Manual clicks still toggle individual sections when not in step-through mode.

#### Issues

The switch at the top of the right column changes from the pipeline to the list of issues:

- **To settle**: problems raised by an agent, or by unshelve when a correction no longer clearly fits
- **Left to the agent**, **Pages in Review**, **Text corrected on this page** (with Undo) and **Settled**

Selecting an issue shows its page, with a panel above it that says what is wrong, what is
recommended and which answers there are. For text, the panel shows the printed line, what was read,
the recommended correction and a field for the user's own. **Export** is refused while an issue is
not settled.

#### Queue

The button "Queue" in the top nav opens the list of books that unshelve's own agent takes through
their work, one after the other. It counts the books that need the user.

- **Add books**: one or more folders, or a folder that holds several books; the files to make, the
  model, whether to proofread, and the most a book may cost. The expected cost is shown before
  anything is added
- **Start** and **Stop**: the page being worked on is finished first, and nothing done is lost
- **Pages made by older code** are processed again before the agent starts on the book
- **Each book** says how far it is, what it has cost, and what it waits for. **Answer** opens it at its
  first question; once all are answered it goes on by itself
- **Most per month**: a limit for all books together
- The work is done while the app runs, and goes on when it is started again

### 7.7 Export Modal

Opened from the top nav "Export ↗" button. Contains three tabs:

#### Tab 1 — PDF
- Output file path (text input, defaults to `<input_dir>/<dirname>.pdf`)
- Page size: A4 / Letter / Detected / Custom (W × H mm)
- Margin: top / bottom / left / right (mm), with a "symmetric" checkbox
- Colour mode: Colour | Greyscale | Black & White (binarised)
- Image compression: JPEG quality (slider 1–100) or lossless PNG
- Include OCR text layer (invisible text for searchability): Yes / No *(only enabled when the selected OCR tool provides block location data; greyed out otherwise — see §9.11)*
- **Export PDF** button

#### Tab 2 — Text
- Output path (directory)
- Granularity: Single file *(chapter/section splitting is a backlog item — see BACKLOG.md)*
- Format: Plain text | Markdown | HTML *(Markdown and HTML are only enabled when Docling is the selected OCR tool, as it is the only tool that natively produces document structure. Other tools produce plain text only — see §9.11)*
- Encoding: UTF-8 (fixed)
- **Export Text** button

#### Tab 3 — EPUB
- Output file path
- Book metadata: Title, Author, Language, ISBN (optional), Cover image (file picker or "use page 1")
- The metadata is kept with the book and shown again at the next export
- Chapters, footnotes and paragraphs are found by themselves (§10.3); an agent can correct them
- Embed images: Pictures and tables | None | An image of every page
- Font: System default | Embed custom font (file picker)
- **Export EPUB** button

### 7.8 Loading & Spinner States

Every long-running operation must show a loading indicator. All spinners use the fixed accent color `#a07850` (defined as `--accent` in the app stylesheet).

**Available Dash loading components** (both already in the dependency list):
- `dcc.Loading` — wraps a component tree; replaces it with a spinner while an in-flight callback is updating it. Minimal boilerplate; preferred for image areas.
- `dmc.Loader` — inline spinner suitable inside buttons and status text.
- `dmc.LoadingOverlay` — semi-transparent overlay on a container; preferred for modals and panels.

| Location | Trigger | Component | Spec |
|----------|---------|-----------|------|
| Editor / Preview (centre column) | Callback returning a processed image is in-flight | `dcc.Loading` wrapping the page `<img>` | `type="circle"`, `color="#a07850"` |
| Page strip thumbnail card | Card's page is actively being processed | `dmc.Loader` absolutely positioned over the thumbnail | `size="xs"`, `color="#a07850"` — replaces the status dot during processing |
| Step-through "▶ Run [Stage]" button | Stage computation in-flight | `dmc.Loader` replaces the button icon/label inline | `size="xs"`, button disabled while in-flight |
| Export modal — active tab body | Export callback in-flight | `dmc.LoadingOverlay` over the tab body | Standard overlay; export button disabled while active |
| Model download notification | First use of a tool whose HuggingFace model is not yet cached locally | `dmc.Notification` containing `dmc.Loader` | Toast: "Downloading [model name]…"; auto-dismissed on completion or error |
| Status bar "Pipeline" field | Any `process_all` batch run in-flight | `dmc.Loader` inline before the status text | `size="xs"`, `color="#a07850"` |
| Stage accordion "Run all" button | Batch stage processing in-flight | `dcc.Loading` wrapping the result-count / progress text below the button | Standard; button disabled while in-flight |

**Architecture note:** `dcc.Interval`-polled status store (§6 State Management) remains the mechanism driving progress updates. The loading components above are the *visual representation* of in-flight state — they do not replace polling.

---

## 8. Callback Architecture & Data Flow

Callbacks are the skeleton of the app. This section defines every `dcc.Store`, which callback owns each one, the patterns used for background work and dynamic components, and how every user action flows through the system.

**Core rules that prevent callback tangles:**
1. Each store has exactly one **full-writer** callback. All other writes use `Patch()` with `allow_duplicate=True`.
2. Every callback uses `prevent_initial_call=True` unless it is one of the four **rendering callbacks** (§8.4) or the app-init callback.
3. Rendering callbacks are pure — they read stores and return layout. They never start background work.
4. Background work (any operation > ~1 second) always uses the **fire → poll → render** pattern (§8.3). No blocking callbacks.

> **No clientside callbacks:** Because this app runs on localhost, Python callbacks have sub-millisecond round-trip times — indistinguishable from in-browser JavaScript. Every callback is a standard Python function. No JavaScript is written or maintained.

---

### 8.1 Client-Side Store Layout

Five `dcc.Store` components are defined in `app.py`. They are the single source of truth for all runtime state.

#### `store-project`
Full project state — mirrors `project.unshelve.json` on disk. See §11 for the complete schema.
```json
{
  "input_dir": "/abs/path/to/images",
  "pages": [ { "index": 0, "filename": "...", "transforms": {...}, "ocr": {...} } ],
  "stage_configs": [ { "stage": "deskew", "tool_name": "hough_deskew", "params": {}, "enabled": true } ],
  "export_settings": { "pdf": {}, "text": {}, "epub": {} }
}
```

#### `store-ui`
Transient session state — not persisted to disk. Reset on app reload.
```json
{
  "selected_page_index": 0,
  "view_mode": "processed",
  "editor_zoom": "fit"
}
```
`view_mode` ∈ `"raw"` | `"processed"` | `"diff"`. When the step-through runner is active, `view_mode` is ignored in favour of `store-step-through.completed_stage_index` (see below).

#### `store-step-through`
State of the step-through runner.
```json
{
  "active": false,
  "completed_stage_index": -1
}
```
`completed_stage_index = -1` means reset (editor shows raw image). `0–6` means the stage at that position in the enabled-stage list has just completed; the editor shows "After: [stage name]".

#### `store-pipeline-status`
Status of any active background pipeline job (single-stage batch or full pipeline).
```json
{
  "running": false,
  "scope": "single_stage_all_pages",
  "stage": "deskew",
  "progress": { "done": 0, "total": 0 },
  "errors": []
}
```
`scope` ∈ `"single_stage_all_pages"` | `"full_pipeline_all_pages"`. `null` when not running.

#### `store-export-status`
Status of an active export operation.
```json
{
  "running": false,
  "format": null,
  "output_path": null,
  "error": null
}
```
`format` ∈ `"pdf"` | `"text"` | `"epub"` | `null`.

---

### 8.2 Update Strategy

**Full writes** replace the entire store value. Used only when the complete store must be rebuilt — loading a project, resetting to defaults.

**Patch writes** use Dash's `Patch()` object to surgically update individual fields. `allow_duplicate=True` must be set on every Output that accepts patches from more than one callback. Example:

```python
from dash import Patch

@callback(
    Output("store-project", "data", allow_duplicate=True),
    Input({"type": "stage-tool-select", "index": MATCH}, "value"),
    State("store-project", "data"),
    prevent_initial_call=True,
)
def update_stage_tool(tool_name, project):
    p = Patch()
    stage_index = ctx.triggered_id["index"]
    p["stage_configs"][stage_index]["tool_name"] = tool_name
    return p
```

**Rule:** If only one callback ever writes a store (e.g., `store-step-through`), `allow_duplicate` is not needed. If multiple callbacks write the same store, every one of them must set `allow_duplicate=True`.

**`prevent_initial_call`:** All callbacks except `cb_init_app` and the four rendering callbacks (§8.4) must set `prevent_initial_call=True`. This prevents spurious callback fires on page load.

---

### 8.3 Background-Task Handshake

Any operation that runs `compute()` on more than one page — or any single-page operation against a DL/OCR tool — is offloaded to a `ProcessPoolExecutor`. The handshake has three phases:

**Phase 1 — Fire**
A "run" button click triggers a callback that:
1. Submits the job to a shared `ProcessPoolExecutor`
2. Full-writes `store-pipeline-status` with `running=True`, `progress.total=N`
3. Returns — the callback itself is now done

**Phase 2 — Poll**
`dcc.Interval` (`id="interval-pipeline"`, default 500 ms) fires repeatedly. `cb_poll_pipeline` reads from a `multiprocessing.Queue` that the worker processes write to:
- For each completed page result in the queue: Patch `store-project` with the updated transforms, Patch `store-pipeline-status` with incremented `progress.done`
- If the job is finished: Patch `store-pipeline-status` with `running=False`

A second callback watches `store-pipeline-status.running`:
```python
@callback(
    Output("interval-pipeline", "disabled"),
    Input("store-pipeline-status", "data"),
)
def toggle_pipeline_interval(status):
    return not status["running"]
```
This disables the interval when idle (no unnecessary server round-trips) and re-enables it the moment a job starts.

**Phase 3 — Render**
The four rendering callbacks (§8.4) listen to `store-project` and `store-pipeline-status`. When those stores change (updated by the poll callback), they automatically re-render the affected UI components. No explicit "refresh" step is needed.

**Export operations** use the same pattern with `dcc.Interval` `id="interval-export"` and `store-export-status`.

---

### 8.4 Rendering Callbacks

These four callbacks are the only ones that do **not** set `prevent_initial_call=True`. They are pure functions: they read stores and produce layout. They never write to stores, never start background work.

| Callback | Inputs | Outputs |
|----------|--------|---------|
| `cb_render_page_strip` | `store-project`, `store-ui`, `store-pipeline-status` | Page strip children (list of thumbnail cards) |
| `cb_render_editor` | `store-ui`, `store-project`, `store-step-through` | Editor image `src`, page counter text, view toggle state, step-through badge |
| `cb_render_pipeline_panel` | `store-project`, `store-step-through`, `store-pipeline-status` | Step-through track nodes, stage accordion children, confidence chips |
| `cb_render_status_bar` | `store-pipeline-status`, `store-project` | Status bar text, pipeline loader visibility |

Because `dcc.Loading` wraps the editor image and the page strip container, Dash automatically shows spinners for those areas while `cb_render_editor` and `cb_render_page_strip` are in-flight. No extra loading logic is needed.

---

### 8.5 Pattern-Matching Callbacks

The page strip contains a variable number of thumbnail cards. Stage accordion rows are also dynamic. Dash's pattern-matching IDs handle both.

**Page strip cards** use `{"type": "page-card", "index": <page_index>}`. Clicking any card:
```python
@callback(
    Output("store-ui", "data", allow_duplicate=True),
    Input({"type": "page-card", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def select_page(n_clicks_list):
    if not any(n_clicks_list):
        raise PreventUpdate
    page_index = ctx.triggered_id["index"]
    p = Patch()
    p["selected_page_index"] = page_index
    return p
```

**Stage accordion controls** use `{"type": "<control-type>", "index": <stage_index>}` where control types include `"stage-tool-select"`, `"stage-param-<name>"`, `"stage-enable-toggle"` (there are no per-stage run buttons — the selected page re-runs automatically when the tool or a computed value changes, and project-wide defaults are applied to all pages from the Settings panel). The `index` is the stage's position in `stage_configs`.

---

### 8.6 Callback Index

Complete list of all server-side callbacks, grouped by module. Each callback has exactly one Output unless marked **(multi-output)**.

#### `callbacks/project_callbacks.py`

| Callback | Input(s) | Output | Notes |
|----------|----------|--------|-------|
| `cb_init_app` | App load (url) | `store-project` (full write), `store-ui` (full write) | Reads the open book from disk again after a refresh; fires on initial call |
| `cb_load_project` | "Open" confirm click + dir path | `store-project` (full write), notification | Scans directory, loads or creates `project.unshelve.json` |
| `cb_save_project` | "Save" button click | Notification | Says that changes are already saved; writes nothing |

#### `callbacks/page_callbacks.py`

| Callback | Input(s) | Output | Notes |
|----------|----------|--------|-------|
| `cb_select_page` | Page-card click (`ALL` pattern) | `store-ui` (Patch) | Sets `selected_page_index` |
| `cb_navigate_page` | Prev / Next button clicks | `store-ui` (Patch) | Clamps to valid range |
| `cb_reorder_pages` | Drag-drop event | `store-project` (Patch) | Reorders `pages` list |
| `cb_remove_page` | Context-menu "Remove" | `store-project` (Patch) | Removes page entry; adjusts `selected_page_index` |
| `cb_insert_blank_page` | Context-menu "Insert blank before/after" | `store-project` (Patch) | Inserts synthetic blank-page entry |
| `cb_duplicate_page` | Context-menu "Duplicate" | `store-project` (Patch) | Inserts copy of the page |
| `cb_reset_page` | "↺ Reset page" button | `store-project` (Patch) | Clears all transforms for current page |

#### `callbacks/editor_callbacks.py`

| Callback | Input(s) | Output | Notes |
|----------|----------|--------|-------|
| `cb_render_editor` | `store-ui`, `store-project`, `store-step-through` | Editor image src, counter, badge **(multi-output)** | Rendering callback; fires on initial call |
| `cb_set_view_mode` | Raw/Processed/Diff toggle | `store-ui` (Patch) | Ignored by editor when step-through is active |
| `cb_set_zoom` | Zoom buttons | `store-ui` (Patch) | `"fit"` \| `"100"` \| `"+1"` \| `"-1"` |

#### `callbacks/pipeline_callbacks.py`

| Callback | Input(s) | Output | Notes |
|----------|----------|--------|-------|
| `cb_render_pipeline_panel` | `store-project`, `store-step-through`, `store-pipeline-status` | Accordion children, track nodes **(multi-output)** | Rendering callback; fires on initial call |
| `cb_update_stage_tool` | Stage tool-select dropdown (`MATCH`) | `store-project` (Patch) | Updates `stage_configs[i].tool_name` |
| `cb_update_stage_param` | Stage param control (`MATCH`) | `store-project` (Patch) | Updates `stage_configs[i].params` |
| `cb_toggle_stage_enabled` | Stage enable toggle (`MATCH`) | `store-project` (Patch) | Updates `stage_configs[i].enabled` |
| `cb_run_page_stage` | "Run page" button (`MATCH`) | `store-project` (Patch) | Runs `compute()` + `apply()` synchronously for one page/one stage; updates transform cache |
| `cb_start_stage_batch` | "Run all" button (`MATCH`) | `store-pipeline-status` (full write) | Submits all-pages job for one stage to executor |
| `cb_start_full_pipeline` | "⇉ Apply all" button | `store-pipeline-status` (full write) | Submits full pipeline job for all pages to executor |
| `cb_step_through_reset` | "↺ Reset" button (runner) | `store-step-through` (full write) | Sets `active=False`, `completed_stage_index=-1` |
| `cb_step_through_advance` | "▶ Run [Stage]" button (runner) | `store-step-through` (Patch), `store-project` (Patch) **(multi-output)** | Runs one stage synchronously on current page; increments `completed_stage_index` |

#### `callbacks/poll_callbacks.py`

| Callback | Input(s) | Output | Notes |
|----------|----------|--------|-------|
| `cb_poll_pipeline` | `interval-pipeline` n_intervals | `store-project` (Patch), `store-pipeline-status` (Patch) **(multi-output)** | Drains the `multiprocessing.Queue`; updates transforms + progress |
| `cb_toggle_pipeline_interval` | `store-pipeline-status` | `interval-pipeline` disabled prop | Enables interval when `running=True`; disables otherwise |
| `cb_poll_export` | `interval-export` n_intervals | `store-export-status` (Patch) | Checks export thread completion; updates status |
| `cb_toggle_export_interval` | `store-export-status` | `interval-export` disabled prop | Same pattern as pipeline interval |
| `cb_render_status_bar` | `store-pipeline-status`, `store-project` | Status bar text, loader visibility **(multi-output)** | Rendering callback; fires on initial call |

#### `callbacks/export_callbacks.py`

| Callback | Input(s) | Output | Notes |
|----------|----------|--------|-------|
| `cb_toggle_export_modal` | "Export ↗" button click; modal close button | Export modal `opened` prop | Toggles the modal open/closed |
| `cb_start_export_pdf` | "Export PDF" button | `store-export-status` (full write) | Starts `export_pdf()` in a background thread |
| `cb_start_export_text` | "Export Text" button | `store-export-status` (full write) | Starts `export_text()` in a background thread |
| `cb_start_export_epub` | "Export EPUB" button | `store-export-status` (full write) | Starts `export_epub()` in a background thread |

---

### 8.7 User Action → Callback Flows

Every user-initiated action is listed below with its complete callback chain. Arrows show the sequence; stores shown in `[brackets]`.

#### Project Management

**Open a project directory**
> Click "Open…" → type path → confirm  
> → `cb_load_project` → full write `[store-project]`  
> → `cb_render_page_strip`, `cb_render_pipeline_panel`, `cb_render_status_bar` re-fire

**Save the project**
> Click "Save"  
> → `cb_save_project` says that changes are saved as they are made. Each callback that changes the book goes through `store/book.py`, which writes the change to disk, holding the book's lock, before the browser shows it

**App startup / reload**
> Browser loads app  
> → `cb_init_app` → full write `[store-project]`, `[store-ui]`  
> → All four rendering callbacks fire

---

#### Page Strip

**Select a page**
> Click thumbnail card  
> → `cb_select_page` (MATCH) → Patch `[store-ui]` `selected_page_index`  
> → `cb_render_editor` re-fires (new page image shown)  
> → `cb_render_page_strip` re-fires (new card highlighted)

**Reorder pages**
> Drag card to new position  
> → `cb_reorder_pages` → Patch `[store-project]` `pages` list  
> → `cb_render_page_strip` re-fires

**Remove / Insert blank / Duplicate page** *(right-click menu)*
> Select context-menu item  
> → `cb_remove_page` / `cb_insert_blank_page` / `cb_duplicate_page` → Patch `[store-project]`  
> → `cb_render_page_strip`, `cb_render_editor` re-fire

---

#### Editor Navigation & View Controls

**Navigate with Prev / Next**
> Click ◄ or ►  
> → `cb_navigate_page` → Patch `[store-ui]` `selected_page_index`  
> → `cb_render_editor`, `cb_render_page_strip` re-fire

**Switch view mode (Raw / Processed / Diff)**
> Click view toggle button  
> → `cb_set_view_mode` → Patch `[store-ui]` `view_mode`  
> → `cb_render_editor` re-fires (different image src returned)

**Change zoom level**
> Click Fit / 100% / + / −  
> → `cb_set_zoom` → Patch `[store-ui]` `editor_zoom`  
> → `cb_render_editor` re-fires

**Reset current page transforms**
> Click "↺ Reset page"  
> → `cb_reset_page` → Patch `[store-project]` (clears transforms for current page)  
> → `cb_render_editor` re-fires (shows raw image)  
> → `cb_render_pipeline_panel` re-fires (confidence chips clear)

---

#### Step-Through Runner

**Reset the runner**
> Click "↺ Reset" (runner)  
> → `cb_step_through_reset` → full write `[store-step-through]` (`active=False`, `completed_stage_index=-1`)  
> → `cb_render_editor` re-fires (shows raw image)  
> → `cb_render_pipeline_panel` re-fires (track resets, all nodes dim)

**Advance one stage**
> Click "▶ Run [Stage]"  
> → `cb_step_through_advance`:  
>   - Reads current page + stage config from `[store-project]` (State)  
>   - Calls `compute()` + `apply()` synchronously  
>   - Saves result to `.unshelve/` cache  
>   - Patch `[store-project]` (transform for current page updated)  
>   - Patch `[store-step-through]` (`completed_stage_index` incremented)  
> → `cb_render_editor` re-fires (shows intermediate result, badge = "After: [stage]")  
> → `cb_render_pipeline_panel` re-fires (current stage node goes green, that accordion section opens)

**All stages complete**
> After the final "▶ Run [Stage]" click  
> → Same flow as above; `cb_render_pipeline_panel` renders "✓ All stages complete" message

---

#### Stage Accordion Config Changes

**Select a different tool**
> Change tool selector dropdown  
> → `cb_update_stage_tool` (MATCH) → Patch `[store-project]` `stage_configs[i].tool_name`  
> → `cb_render_pipeline_panel` re-fires (parameter form updated for new tool)

**Adjust a parameter**
> Move slider / change select  
> → `cb_update_stage_param` (MATCH) → Patch `[store-project]` `stage_configs[i].params`

**Enable / disable a stage**
> Click enable toggle  
> → `cb_toggle_stage_enabled` (MATCH) → Patch `[store-project]` `stage_configs[i].enabled`  
> → `cb_render_pipeline_panel` re-fires (track node dim/lit)

---

#### Running the Pipeline

**Run a single stage on the current page**
> Click "Run page" in stage accordion  
> → `cb_run_page_stage` (MATCH):  
>   - Calls `compute()` + `apply()` synchronously (with `dcc.Loading` spinner on editor)  
>   - Saves result to cache  
>   - Patch `[store-project]` (transform updated)  
> → `cb_render_editor` re-fires (updated processed image)  
> → `cb_render_pipeline_panel` re-fires (confidence chip updated)

**Run a single stage on all pages (batch)**
> Click "Run all" in stage accordion  
> → `cb_start_stage_batch` (MATCH):  
>   - Submits job to `ProcessPoolExecutor`  
>   - Full write `[store-pipeline-status]` (`running=True`, `scope="single_stage_all_pages"`)  
> → `cb_toggle_pipeline_interval` fires → enables `interval-pipeline`  
> → `[interval-pipeline]` fires every 500 ms → `cb_poll_pipeline`:  
>   - Drains `multiprocessing.Queue`  
>   - Patch `[store-project]` (each completed page's transform)  
>   - Patch `[store-pipeline-status]` (progress.done++)  
>   - When done: Patch `[store-pipeline-status]` (`running=False`)  
> → `cb_toggle_pipeline_interval` fires → disables `interval-pipeline`  
> → `cb_render_page_strip` re-fires throughout (spinners on cards → done dots)  
> → `cb_render_status_bar` re-fires (progress counter updates)

**Run the full pipeline on all pages**
> Click "⇉ Apply all"  
> → `cb_start_full_pipeline`:  
>   - Submits full pipeline job  
>   - Full write `[store-pipeline-status]` (`running=True`, `scope="full_pipeline_all_pages"`)  
> → Same polling flow as single-stage batch above

---

#### Export

**Open the export modal**
> Click "Export ↗"  
> → `cb_toggle_export_modal` → sets modal `opened=True`

**Export to PDF / Text / EPUB**
> Click "Export PDF" (or Text / EPUB)  
> → `cb_start_export_pdf` / `_text` / `_epub`:  
>   - Starts exporter function in a background thread  
>   - Full write `[store-export-status]` (`running=True`, `format="pdf"`)  
> → `cb_toggle_export_interval` fires → enables `interval-export`  
> → `dmc.LoadingOverlay` activates over modal tab body (driven by `store-export-status.running`)  
> → `[interval-export]` fires → `cb_poll_export`:  
>   - Checks thread completion  
>   - When done: Patch `[store-export-status]` (`running=False`, `output_path=X`)  
> → `cb_toggle_export_interval` fires → disables `interval-export`  
> → `dmc.LoadingOverlay` deactivates  
> → `dmc.Notification` toast: "✓ Exported to [path]"

---

#### Model Download

**First use of a DL tool whose model is not cached**
> `compute()` is called (from any "run" action)  
> → `_load_model()` triggers HuggingFace download in the worker process  
> → Worker sends `{"type": "model_download_start", "model_id": "..."}` to `multiprocessing.Queue`  
> → `cb_poll_pipeline` picks up the event  
> → Patch `[store-pipeline-status]` with download notification metadata  
> → `cb_render_status_bar` shows `dmc.Notification` toast: "Downloading [model name]…"  
> → When download completes, worker sends `{"type": "model_download_done", ...}`  
> → Toast auto-dismissed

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
| `ppocr_tool` | PP-OCRv6 (PaddleOCR's models, run on PyTorch by RapidOCR) — the default; most accurate on the sample books; per-word bounding boxes, fitted to the print afterwards | Yes | No — plain text only |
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
