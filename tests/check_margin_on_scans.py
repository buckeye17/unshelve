"""Manual visual check: run deskew → crop → enhance → margin over the sample
scans in tests/test_images/ and write side-by-side previews (original scan |
reconstructed page) to tests/test_images/margin_check_output/.

Also prints the detected paper box, text gaps, and chosen padding per page so
margin consistency across pages can be eyeballed numerically.

Usage:  python -m tests.check_margin_on_scans
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMG_DIR = Path(__file__).parent / "test_images"
OUT_DIR = IMG_DIR / "margin_check_output"
PANEL_H = 900

STAGES = [
    {"stage": "deskew",  "tool_name": "hough_deskew",        "params": {}, "enabled": True},
    {"stage": "crop",    "tool_name": "tight_text_crop",     "params": {}, "enabled": True},
    {"stage": "enhance", "tool_name": "clahe_enhance",       "params": {}, "enabled": True},
    {"stage": "margin",  "tool_name": "reconstruct_margins", "params": {}, "enabled": True},
]


def _panel(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = PANEL_H / h
    out = cv2.resize(img, (max(1, int(w * s)), PANEL_H))
    return out if out.ndim == 3 else cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)


def main() -> None:
    from pipeline.runner import process_page

    OUT_DIR.mkdir(exist_ok=True)
    scans = sorted(
        p for p in IMG_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    if not scans:
        print(f"No scans found in {IMG_DIR}")
        return

    from pipeline.registry import get_tool

    for path in scans:
        image = np.array(Image.open(path).convert("RGB"))
        transforms = process_page(image, STAGES, file_path=str(path))

        crop_p = transforms.get("crop", {}).get("params", {})
        margin_t = transforms.get("margin", {})
        margin_p = margin_t.get("params", {})
        warns = [w for t in transforms.values() for w in t.get("warnings", [])]

        # Re-apply the chain to get the final image (process_page only caches
        # to disk when given a cache_dir)
        current = image.copy()
        for cfg in STAGES:
            t = transforms.get(cfg["stage"])
            if t and t.get("params"):
                current = get_tool(cfg["stage"], t["tool_name"])["apply"](current, t)

        cb, pb = crop_p.get("crop_box"), crop_p.get("page_box")
        gaps = None
        if cb and pb:
            gaps = [cb[0] - pb[0], cb[1] - pb[1], pb[2] - cb[2], pb[3] - cb[3]]
        print(f"{path.name}: paper={pb} text={cb} gaps(LTRB)={gaps} "
              f"pad={margin_p.get('pad_px')} fill={margin_p.get('fill_rgb')} "
              f"out={current.shape[1]}x{current.shape[0]}"
              f"{'  WARN: ' + ' | '.join(warns) if warns else ''}")

        divider = np.full((PANEL_H, 6, 3), (160, 60, 60), dtype=np.uint8)
        combo = np.hstack([_panel(image), divider, _panel(current)])
        Image.fromarray(combo).save(OUT_DIR / f"{path.stem}_margin.jpg", quality=80)

    print(f"\n-> previews in {OUT_DIR}")


if __name__ == "__main__":
    main()
