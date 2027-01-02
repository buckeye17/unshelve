"""App-wide constants and defaults."""
import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

# A book directory keeps its page scans in a jpgs/ subfolder (the scanner
# layout); a flat folder of images is also accepted. Everything else — the
# .unshelve cache, the project file, export outputs — lives at the top level.
IMAGES_SUBDIR = "jpgs"
# Beside the scans: pages that were scanned again. Each is used in place of the
# scan with its name, which stays as it is.
RESCANS_SUBDIR = "rescans"
CLOSE_UPS_SUBDIR = "closeups"       # photos of single lines


def gpu_available() -> bool:
    """True when the installed torch build can see a CUDA GPU (cached).

    The OCR readers (EasyOCR for page numbers, PP-OCRv6 for the OCR stage)
    run on the GPU when available; the OpenCV stages stay on CPU, parallelised
    across cores by the batch process pool."""
    global _GPU_AVAILABLE
    if _GPU_AVAILABLE is None:
        try:
            import torch
            _GPU_AVAILABLE = bool(torch.cuda.is_available())
        except Exception:
            _GPU_AVAILABLE = False
    return _GPU_AVAILABLE


_GPU_AVAILABLE: bool | None = None


def images_dir(input_dir) -> Path:
    """The folder holding the page scans: <book>/jpgs/ when it exists, else
    the book folder itself."""
    p = Path(input_dir)
    sub = p / IMAGES_SUBDIR
    return sub if sub.is_dir() else p


def images_in(folder) -> list[Path]:
    """The images in this very folder, by name; none if there is no folder."""
    try:
        return sorted((f for f in Path(folder).iterdir()
                       if f.suffix.lower() in SUPPORTED_EXTENSIONS),
                      key=lambda f: f.name)
    except (FileNotFoundError, NotADirectoryError):
        return []


def scan_path(input_dir, filename: str) -> Path:
    """Where the scan of a page is: the one in rescans/, or else the first
    one. A page scanned again may have become another kind of image, such as
    .png for a .jpg."""
    folder = images_dir(input_dir)
    first, again = folder / filename, folder / RESCANS_SUBDIR / filename
    if again.exists():
        return again
    return next((f for f in images_in(again.parent)
                 if f.stem.lower() == first.stem.lower()
                 and not (folder / f.name).exists()), first)


BASE_DIR = Path(__file__).parent
CACHE_DIR_NAME = ".unshelve"
PROJECT_FILE_NAME = "project.unshelve.json"

# ── Server ────────────────────────────────────────────────────────────────────
APP_TITLE = "unshelve"
PORT = int(os.environ.get("PORT", 8050))
# Dash's developer tools draw over the buttons at the bottom of the page, so
# they are off unless asked for.
DEBUG = os.environ.get("UNSHELVE_DEBUG", "") not in ("", "0")

# ── Pipeline ──────────────────────────────────────────────────────────────────
STAGE_ORDER = ["orientation", "deskew", "dewarp", "crop", "enhance", "margin",
               "scale", "binarize", "ocr"]

DEFAULT_STAGE_CONFIGS = [
    {"stage": "orientation",  "tool_name": "exif_tool",                "params": {}, "enabled": True},
    {"stage": "deskew",       "tool_name": "hough_deskew",             "params": {}, "enabled": True},
    {"stage": "dewarp",       "tool_name": "dnn_dewarp",               "params": {}, "enabled": False},
    {"stage": "crop",         "tool_name": "tight_text_crop",          "params": {}, "enabled": True},
    {"stage": "enhance",      "tool_name": "clahe_enhance",            "params": {}, "enabled": True},
    {"stage": "margin",       "tool_name": "reconstruct_margins",      "params": {}, "enabled": True},
    {"stage": "scale",        "tool_name": "uniform_scale",            "params": {}, "enabled": True},
    {"stage": "binarize",     "tool_name": "auto_binarize",            "params": {}, "enabled": True},
    {"stage": "ocr",          "tool_name": "ppocr_tool",               "params": {}, "enabled": False},
]

STAGE_DISPLAY_NAMES = {
    "orientation": "Orientation",
    "deskew":      "Deskew",
    "dewarp":      "Dewarp",
    "crop":        "Crop",
    "enhance":     "Enhance",
    "margin":      "Margins",
    "scale":       "Scale",
    "binarize":    "Binarize",
    "ocr":         "OCR",
}

STAGE_DESCRIPTIONS = {
    "orientation": "Detect and correct 90°/180°/270° camera rotation using EXIF data or computer vision.",
    "deskew":      "Correct slight angular skew (up to ~15°) caused by imprecise placement on the scanner bed.",
    "dewarp":      "Correct perspective distortion (keystoning) and page curl from phone captures.",
    "crop":        "Detect and trim non-page area: desk surface, scanner lid, dark borders, fingers.",
    "enhance":     "Normalise illumination and contrast; optionally binarise to clean black-on-white.",
    "margin":      "Rebuild clean, uniform page margins around the cropped text, preserving each page's original text placement.",
    "scale":       "Normalise all pages to a consistent physical size and DPI for uniform PDF output.",
    "binarize":    "Convert largely black-and-white pages to crisp black-on-white; pages with colour or photographs pass through unchanged.",
    "ocr":         "Read the text of the finished pages. Required for text/EPUB export and the PDF text layer.",
}

# ── Image ─────────────────────────────────────────────────────────────────────
THUMBNAIL_WIDTH = 150
THUMBNAIL_QUALITY = 70
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp", ".heic", ".heif"}

# ── Polling ───────────────────────────────────────────────────────────────────
# How often the web app looks for what has changed
WATCH_MS = 3000

# ── What a new project starts from ────────────────────────────────────────────
DEFAULT_PROJECT = {
    "version": "1",
    "input_dir": None,
    "pages": [],
    "issues": [],
    "stage_configs": DEFAULT_STAGE_CONFIGS,
    "export_settings": {
        "pdf": {
            "output_path": None, "page_size": "Detected",
            "margin_top": 0, "margin_bottom": 0, "margin_left": 0, "margin_right": 0,
            "symmetric_margins": True, "colour_mode": "Colour",
            "jpeg_quality": 85, "lossless": False, "include_ocr_layer": True,
            "custom_width_mm": 210, "custom_height_mm": 297,
        },
        "text": {"output_dir": None, "format": "Plain text", "granularity": "Single file"},
        "epub": {
            "output_path": None, "title": "", "author": "", "language": "en",
            "isbn": "", "cover_image": None, "embed_images": "Pictures",
        },
    },
}
