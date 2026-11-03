"""Margin-consistency metric over a processed book's cached transforms.

Reads <book>/.unshelve/*_transforms.json (written by a batch run) and
reports, per book, the spread of the reconstructed page geometry:

- detected paper box size (the crop stage's page_box),
- output canvas size (text box + margin pads — what the margin stage emits),
- each margin as % of the canvas, split by scan parity (recto/verso).

Low standard deviations = consistent margins. This is the before/after
number for the book-level margin normalisation (Phase 2 of
PLAN_blank_pages_and_margins.md).

With --simulate, also prints the same statistics as they would be after
the normalisation pass (pipeline.book.margins), without touching the book.

With --recrop, the cached crop geometry is ignored: deskew + crop are
recomputed in memory from the raw scans (nothing on disk is touched), so
crop-stage changes can be evaluated against a fully processed book
without re-running it.

Usage:  python -m tests.check_margin_consistency <book-dir> [...]
            [--simulate] [--recrop]
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path


def _entry(transforms: dict, stage: str) -> dict:
    """Stage params from either cache format (ToolResult or store dicts)."""
    e = transforms.get(stage) or {}
    return e.get("params") or {}


def _parity(filename: str) -> str:
    from pipeline.book.margins import page_parity
    return page_parity(filename)


def load_book(book_dir: Path) -> list[dict]:
    """One record per page with crop geometry and margin pads."""
    records = []
    for p in sorted((book_dir / ".unshelve").glob("*_transforms.json")):
        try:
            tf = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        crop = _entry(tf, "crop")
        cb, pb = crop.get("crop_box"), crop.get("page_box")
        pad = _entry(tf, "margin").get("pad_px")
        if not cb or not pb or not pad:
            continue
        name = p.name.replace("_transforms.json", "")
        records.append({
            "name": name,
            "parity": _parity(name),
            "text_w": cb[2] - cb[0], "text_h": cb[3] - cb[1],
            "page_w": pb[2] - pb[0], "page_h": pb[3] - pb[1],
            "gaps": [cb[0] - pb[0], cb[1] - pb[1], pb[2] - cb[2], pb[3] - cb[3]],
            "pad": list(pad),
            "crop_box": list(cb), "page_box": list(pb),
            "image_size": crop.get("image_size"),
            "transforms": tf,
        })
    return records


_RECROP_STAGES = [
    {"stage": "deskew", "tool_name": "hough_deskew",    "params": {}, "enabled": True},
    {"stage": "crop",   "tool_name": "tight_text_crop", "params": {}, "enabled": True},
]


def _recrop_worker(path_str: str) -> dict | None:
    """Recompute deskew+crop for one raw scan (module-level: spawn-safe)."""
    from pipeline.runner import process_page
    from store.cache import load_image
    path = Path(path_str)
    try:
        image = load_image(path)
    except Exception:
        return None
    transforms = process_page(image, _RECROP_STAGES, file_path=path_str)
    crop = (transforms.get("crop") or {}).get("params") or {}
    cb, pb = crop.get("crop_box"), crop.get("page_box")
    if not cb or not pb:
        return None
    return {
        "name": path.stem,
        "parity": _parity(path.name),
        "text_w": cb[2] - cb[0], "text_h": cb[3] - cb[1],
        "page_w": pb[2] - pb[0], "page_h": pb[3] - pb[1],
        "gaps": [cb[0] - pb[0], cb[1] - pb[1], pb[2] - cb[2], pb[3] - cb[3]],
        "pad": [0, 0, 0, 0],
        "crop_box": list(cb), "page_box": list(pb),
        "image_size": crop.get("image_size"),
        "transforms": {"crop": {"params": crop}},
        "warnings": (transforms.get("crop") or {}).get("warnings") or [],
    }


def recrop_book(book_dir: Path) -> list[dict]:
    """Fresh crop geometry for every raw scan of *book_dir*, in parallel."""
    import concurrent.futures
    from config import images_dir, SUPPORTED_EXTENSIONS
    scans = sorted(p for p in images_dir(book_dir).iterdir()
                   if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    records = []
    with concurrent.futures.ProcessPoolExecutor() as ex:
        for i, rec in enumerate(ex.map(_recrop_worker, (str(p) for p in scans),
                                       chunksize=4)):
            if rec is not None:
                records.append(rec)
            if (i + 1) % 50 == 0:
                print(f"    recrop {i + 1}/{len(scans)}", flush=True)
    return records


def _stats(values: list[float]) -> str:
    if not values:
        return "—"
    med = statistics.median(values)
    sd = statistics.pstdev(values) if len(values) > 1 else 0.0
    return f"med {med:7.1f}  sd {sd:6.1f}  [{min(values):.0f}..{max(values):.0f}]"


def report(records: list[dict], title: str) -> None:
    print(f"\n  {title} ({len(records)} pages)")
    canvas_w = [r["text_w"] + r["pad"][0] + r["pad"][2] for r in records]
    canvas_h = [r["text_h"] + r["pad"][1] + r["pad"][3] for r in records]
    print(f"    paper w   {_stats([r['page_w'] for r in records])}")
    print(f"    paper h   {_stats([r['page_h'] for r in records])}")
    print(f"    canvas w  {_stats(canvas_w)}")
    print(f"    canvas h  {_stats(canvas_h)}")
    for parity in ("odd", "even"):
        rs = [r for r in records if r["parity"] == parity]
        for side, label in ((0, "left"), (2, "right"), (1, "top"), (3, "bottom")):
            pct = [100.0 * r["pad"][side] /
                   (r["text_w"] + r["pad"][0] + r["pad"][2] if side in (0, 2)
                    else r["text_h"] + r["pad"][1] + r["pad"][3])
                   for r in rs
                   if (r["text_w"] + r["pad"][0] + r["pad"][2]) > 0
                   and (r["text_h"] + r["pad"][1] + r["pad"][3]) > 0]
            print(f"    {parity:4s} {label:6s} %  {_stats(pct)}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    simulate = "--simulate" in sys.argv
    recrop = "--recrop" in sys.argv
    if not args:
        print(__doc__)
        return
    for arg in args:
        book_dir = Path(arg)
        if recrop:
            simulate = True
            records = recrop_book(book_dir)
            n_junk = sum(1 for r in records
                         if any("border band" in w for w in r.get("warnings", [])))
            print(f"\n{book_dir.name}: {len(records)} pages recropped "
                  f"({n_junk} with border-band junk removed)")
        else:
            records = load_book(book_dir)
            print(f"\n{book_dir.name}: {len(records)} pages with crop+margin transforms")
        if not records:
            continue
        if not recrop:
            # Full text pages only: the consistency target. Short pages
            # (chapter ends, title pages) legitimately differ vertically.
            med_tw = statistics.median(r["text_w"] for r in records)
            med_th = statistics.median(r["text_h"] for r in records)
            full = [r for r in records
                    if r["text_w"] >= 0.9 * med_tw and r["text_h"] >= 0.9 * med_th]
            report(records, "all pages")
            report(full, "full text pages")

        if simulate:
            from pipeline.book.margins import book_design, pads_for_page
            design = book_design([(r["name"], r["transforms"]) for r in records])
            if design is None:
                print("    (no design — too few reliable pages)")
                continue
            print(f"\n  normalised (simulated): canvas {design['canvas']}")
            sim = []
            for r in records:
                pad = pads_for_page(design, _entry(r["transforms"], "crop"))
                if pad is None:
                    continue
                sim.append({**r, "pad": pad})
            med_tw = statistics.median(r["text_w"] for r in sim)
            med_th = statistics.median(r["text_h"] for r in sim)
            full = [r for r in sim
                    if r["text_w"] >= 0.9 * med_tw and r["text_h"] >= 0.9 * med_th]
            report(sim, "all pages (normalised)")
            report(full, "full text pages (normalised)")


if __name__ == "__main__":
    main()
