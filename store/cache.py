"""On-disk thumbnail and processed-image cache.

All cached files live under  <input_dir>/.unshelve/
"""
from __future__ import annotations
import base64
import io
import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from store.files import replace_file

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


# ── Helpers ────────────────────────────────────────────────────────────────────

def _np_to_pil(image: np.ndarray) -> Image.Image:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return Image.fromarray(image)


def _pil_to_np(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"))


def load_image(path: Path) -> np.ndarray:
    """Load any supported image from *path* and return as H×W×3 uint8 RGB array."""
    img = Image.open(path).convert("RGB")
    return np.array(img)


def numpy_to_b64(image: np.ndarray, fmt: str = "JPEG", quality: int = 85) -> str:
    """Encode a numpy image as a data-URI string."""
    pil = _np_to_pil(image)
    if fmt == "JPEG" and pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")
    buf = io.BytesIO()
    pil.save(buf, format=fmt, quality=quality if fmt == "JPEG" else None, optimize=True)
    buf.seek(0)
    enc = base64.b64encode(buf.read()).decode()
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{enc}"


def path_to_b64(path: Path) -> Optional[str]:
    """Read a cached file and return a data-URI string."""
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        enc = base64.b64encode(fh.read()).decode()
    suffix = path.suffix.lower()
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}.get(suffix.lstrip("."), "image/jpeg")
    return f"data:{mime};base64,{enc}"


# In a page's *_transforms.json, next to its stages
_COMMIT = "_commit"
KEEP_COMMIT = object()


# ── Cache class ────────────────────────────────────────────────────────────────

class ImageCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Path helpers ──────────────────────────────────────────────────────────

    def thumb_path(self, filename: str) -> Path:
        return self.cache_dir / (Path(filename).stem + "_thumb.jpg")

    def processed_path(self, filename: str) -> Path:
        return self.cache_dir / (Path(filename).stem + "_processed.png")

    def stage_path(self, filename: str, stage: str) -> Path:
        return self.cache_dir / (Path(filename).stem + f"_{stage}.png")

    def transforms_path(self, filename: str) -> Path:
        return self.cache_dir / (Path(filename).stem + "_transforms.json")

    def ocr_path(self, filename: str) -> Path:
        return self.cache_dir / (Path(filename).stem + "_ocr.json")

    def page_number_path(self, filename: str) -> Path:
        return self.cache_dir / (Path(filename).stem + "_pagenum.json")

    def blank_path(self, filename: str) -> Path:
        return self.cache_dir / (Path(filename).stem + "_blank.json")

    def marks_path(self, filename: str) -> Path:
        return self.cache_dir / (Path(filename).stem + "_marks.json")

    # ── Save / load ───────────────────────────────────────────────────────────

    def save_image(self, path: Path, image: np.ndarray) -> None:
        """In one step: a page counts as processed once its image exists, so
        a run that is cut off must not leave half of one."""
        kind = Image.registered_extensions()[path.suffix.lower()]
        replace_file(path, lambda temp: _np_to_pil(image).save(temp, kind))

    def load_image(self, path: Path) -> Optional[np.ndarray]:
        if not path.exists():
            return None
        return _pil_to_np(Image.open(path))

    def save_thumbnail(self, filename: str, image: np.ndarray, width: int = 150) -> Path:
        pil = _np_to_pil(image)
        ratio = width / pil.width
        h = int(pil.height * ratio)
        thumb = pil.resize((width, h), Image.LANCZOS)
        p = self.thumb_path(filename)
        thumb.save(p, format="JPEG", quality=70, optimize=True)
        return p

    def save_processed(self, filename: str, image: np.ndarray) -> None:
        """Save a page's finished image and thumbnail. The text read from the
        image it replaces goes first, so it can never outlive it."""
        self.ocr_path(filename).unlink(missing_ok=True)
        self.save_image(self.processed_path(filename), image)
        self.save_thumbnail(filename, image)

    def save_transforms(self, filename: str, transforms: dict,
                        commit: Optional[str] = KEEP_COMMIT) -> None:
        """*commit* is the code that processed the page from its scan; left
        out, the page keeps the one it has."""
        if commit is KEEP_COMMIT:
            try:
                commit = self.load_page_result(filename)[1]
            except ValueError:
                commit = None
        data = {**transforms, _COMMIT: commit} if commit else transforms
        self.transforms_path(filename).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_page_result(self, filename: str) -> tuple[Optional[dict], Optional[str]]:
        """(transforms, the commit that made them), None for what is unknown."""
        p = self.transforms_path(filename)
        if not p.exists():
            return None, None
        data = json.loads(p.read_text(encoding="utf-8"))
        commit = data.pop(_COMMIT, None)
        return data, commit

    def load_transforms(self, filename: str) -> Optional[dict]:
        return self.load_page_result(filename)[0]

    def save_ocr(self, filename: str, ocr_result: dict) -> None:
        self.ocr_path(filename).write_text(json.dumps(ocr_result), encoding="utf-8")

    def load_ocr(self, filename: str) -> Optional[dict]:
        p = self.ocr_path(filename)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return None  # cut short while writing: as good as missing

    def save_page_number(self, filename: str, data: dict) -> None:
        self.page_number_path(filename).write_text(json.dumps(data), encoding="utf-8")

    def load_page_number(self, filename: str) -> Optional[dict]:
        p = self.page_number_path(filename)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def save_blank(self, filename: str, data: dict) -> None:
        self.blank_path(filename).write_text(json.dumps(data), encoding="utf-8")

    def load_blank(self, filename: str) -> Optional[dict]:
        p = self.blank_path(filename)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def save_marks(self, filename: str, data: dict) -> None:
        self.marks_path(filename).write_text(json.dumps(data), encoding="utf-8")

    def load_marks(self, filename: str) -> Optional[dict]:
        try:
            return json.loads(self.marks_path(filename).read_text("utf-8"))
        except (OSError, ValueError):
            return None

    # ── Convenience ──────────────────────────────────────────────────────────

    def thumb_b64(self, filename: str) -> Optional[str]:
        return path_to_b64(self.thumb_path(filename))

    def processed_b64(self, filename: str) -> Optional[str]:
        return path_to_b64(self.processed_path(filename))

    def stage_b64(self, filename: str, stage: str) -> Optional[str]:
        return path_to_b64(self.stage_path(filename, stage))
