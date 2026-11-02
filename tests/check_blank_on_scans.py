"""Blank-page detection metric: run the book-pass detector over every sample
scan in tests/test_images/<book>/ and score it against the hand labels in
tests/blank_labels.json (keys "<book-slug>/<filename>", true = blank; every
unlisted image is content).

Prints per-book and overall counts, every misclassification, and the two
error types separately: a *missed content* page (content classified blank)
is far worse than a *kept blank* — the target is 100% content recall.

Needs the EasyOCR detector (GPU if available); the first run downloads the
CRAFT weights. Populate the sample folders with tests/sample_library_scans.py.

Usage:  python -m tests.check_blank_on_scans [book-slug ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG_DIR = Path(__file__).parent / "test_images"
LABELS_FILE = Path(__file__).parent / "blank_labels.json"
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def main() -> None:
    from pipeline.book.blank_pages import detect_blank

    labels = {k: v for k, v in json.loads(LABELS_FILE.read_text()).items()
              if not k.startswith("_")}
    only = set(sys.argv[1:])
    books = sorted(d for d in IMG_DIR.iterdir()
                   if d.is_dir() and not d.name.startswith(".")
                   and not d.name.endswith("_output")
                   and (not only or d.name in only))

    tp = fp = fn = tn = 0          # positive class = blank
    for book in books:
        b_tp = b_fp = b_fn = b_tn = 0
        for p in sorted(book.iterdir()):
            if p.suffix.lower() not in EXTS:
                continue
            truth = labels.get(f"{book.name}/{p.name}", False) is True
            image = np.array(Image.open(p).convert("RGB"))
            d = detect_blank(image)
            pred = d["detected_blank"]
            if pred and truth:
                b_tp += 1
            elif pred and not truth:
                b_fp += 1
                print(f"  MISSED CONTENT (blanked): {book.name}/{p.name}  "
                      f"sharp={d['sharp']} boxes={d['text_boxes']}")
            elif not pred and truth:
                b_fn += 1
                print(f"  kept blank: {book.name}/{p.name}  "
                      f"sharp={d['sharp']} boxes={d['text_boxes']}")
            else:
                b_tn += 1
        print(f"{book.name}: blanks {b_tp}/{b_tp + b_fn} found, "
              f"content {b_tn}/{b_tn + b_fp} kept")
        tp, fp, fn, tn = tp + b_tp, fp + b_fp, fn + b_fn, tn + b_tn

    total = tp + fp + fn + tn
    print(f"\nOverall ({total} pages): "
          f"blank recall {tp}/{tp + fn}, "
          f"blank precision {tp}/{tp + fp if tp + fp else 0}, "
          f"content recall {tn}/{tn + fp}")
    if fp:
        print(f"*** {fp} content page(s) misclassified as blank — "
              f"content recall must stay 100%. ***")


if __name__ == "__main__":
    main()
