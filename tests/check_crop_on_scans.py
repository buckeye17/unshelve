"""Manual visual check: run every crop tool over the sample scans in
tests/test_images/<book>/ and write annotated overlays to
tests/test_images/crop_check_output/<book>/.

Each overlay shows the original scan (downscaled) with one coloured
outline per crop tool, plus a legend with the tool's confidence.
Populate the per-book sample folders with tests/sample_library_scans.py.

Usage:  python -m tests.check_crop_on_scans [book-slug ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMG_DIR = Path(__file__).parent / "test_images"
OUT_DIR = IMG_DIR / "crop_check_output"
MAX_DIM = 900

# BGR-free (we stay in RGB throughout)
TOOL_COLOURS = {
    "contour_crop":      (230, 60, 60),    # red
    "dl_crop":           (240, 160, 40),   # orange
    "edge_profile_crop": (60, 200, 80),    # green
    "text_region_crop":  (70, 130, 240),   # blue
    "page_quad_crop":    (200, 70, 220),   # magenta
    "tight_text_crop":   (0, 200, 200),    # cyan
}


def _tool_outline(result: dict) -> np.ndarray | None:
    params = result.get("params", {})
    if "crop_box" in params:
        l, t, r, b = params["crop_box"]
        return np.array([[l, t], [r, t], [r, b], [l, b]], dtype=np.float64)
    if "page_quad" in params:
        return np.array(params["page_quad"], dtype=np.float64).reshape(4, 2)
    return None


def _insets(box: list, ink: np.ndarray) -> str:
    """Whitespace (px) between each box edge and the nearest ink inside it —
    the residual margin a tight crop is supposed to eliminate."""
    l, t, r, b = (int(v) for v in box)
    region = ink[t:b, l:r]
    ys, xs = np.nonzero(region)
    if xs.size == 0:
        return "insets=(no ink in box)"
    return (f"insets L={xs.min()} T={ys.min()} "
            f"R={region.shape[1] - 1 - xs.max()} B={region.shape[0] - 1 - ys.max()}")


def _book_scans(only: list[str]) -> list[Path]:
    """All sample scans, grouped by book subfolder (skipping output dirs)."""
    books = sorted(
        d for d in IMG_DIR.iterdir()
        if d.is_dir() and not d.name.endswith("_check_output")
        and not d.name.startswith(".")  # app cache folders (.unshelve)
        and (not only or d.name in only)
    )
    return [
        p for d in books for p in sorted(d.iterdir())
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    ]


def main() -> None:
    from pipeline.registry import REGISTRY

    scans = _book_scans(sys.argv[1:])
    if not scans:
        print(f"No scans found under {IMG_DIR} (run tests/sample_library_scans.py)")
        return

    from pipeline.stages.crop.tight_text_crop import _ink_mask

    for path in scans:
        image = np.array(Image.open(path).convert("RGB"))
        h, w = image.shape[:2]
        scale = min(1.0, MAX_DIM / max(h, w))
        overlay = cv2.resize(image, (int(w * scale), int(h * scale)))
        ink = _ink_mask(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))

        print(f"\n=== {path.parent.name}/{path.name} ({w}x{h}) ===")
        legend_y = 24
        for tool in REGISTRY["crop"]:
            name = tool["name"]
            colour = TOOL_COLOURS.get(name, (255, 255, 0))
            try:
                result = tool["compute"](image, {})
            except Exception as exc:
                print(f"  {name:20s} ERROR: {exc}")
                continue

            outline = _tool_outline(dict(result))
            conf = result.get("confidence")
            warns = "; ".join(result.get("warnings", []))
            tightness = ""
            if "crop_box" in result.get("params", {}):
                tightness = "  " + _insets(result["params"]["crop_box"], ink)
            print(f"  {name:20s} conf={conf}  {outline.ravel().astype(int).tolist() if outline is not None else '-'}"
                  f"{tightness}{'  [' + warns + ']' if warns else ''}")

            if outline is not None:
                pts = (outline * scale).astype(np.int32)
                cv2.polylines(overlay, [pts], isClosed=True, color=colour, thickness=3)
            cv2.putText(overlay, f"{name} ({conf})", (10, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
            legend_y += 24

        out_dir = OUT_DIR / path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{path.stem}_overlay.jpg"
        Image.fromarray(overlay).save(out_path, quality=80)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
