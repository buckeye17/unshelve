"""How many letter-like marks standing in a row the crop finds on blank pages
(tests/blank_labels.json) and on sparse pages, at several contrast limits.
Used to choose _PRINT_ROW_* in tight_text_crop.

    python -m tests.check_sparse_print ["<book>:<page>,<page>" ...]
"""
from __future__ import annotations
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CONTRASTS = (60, 80, 100, 120)


def _measure(job):
    import cv2
    import numpy as np
    from pipeline.stages.crop import tight_text_crop as t
    from store.cache import load_image
    path, label = job
    image = load_image(path)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    ink = t._ink_mask(gray)
    _, foreign, _ = t._removal_mask(image, gray, ink)
    if foreign is not None:
        ink[foreign] = 0
    everywhere = np.ones(gray.shape, bool)
    return label, path, [len(t.covered_print_marks(gray, ink, everywhere, c))
                         for c in CONTRASTS]


def main(specs: list[str]) -> None:
    from pipeline.runner import _start_page_worker
    from tests.check_pages import LIBRARY, _scans
    jobs = []
    labels = json.loads((Path(__file__).parent / "blank_labels.json").read_text())
    images = Path(__file__).parent / "test_images"
    jobs += [(images / name, "blank") for name, blank in labels.items()
             if blank is True and (images / name).exists()]
    for spec in specs:
        name, _, numbers = spec.rpartition(":")
        images = _scans(Path(name) if Path(name).is_dir() else LIBRARY / name)
        jobs += [(images[int(n) - 1], "sparse") for n in numbers.split(",")]
    print("marks at contrast", CONTRASTS)
    with ProcessPoolExecutor(8, initializer=_start_page_worker) as pool:
        for label, path, counts in pool.map(_measure, jobs):
            print(f"{label:7}{counts!s:24}{path.parent.parent.name[:20]}/{path.parent.name[:12]} {path.name}")


if __name__ == "__main__":
    main(sys.argv[1:])
