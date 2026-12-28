"""Do corrections to the text hold when a page is processed again?

    python -m tests.check_corrections [<pages-dir> <truth-dir>]

Every line of the hand-transcribed pages that is misread gets a correction
from its transcription, once as an agent makes it and once as settled by the
user. Then the page is read again from a slightly different image, as another
version of the processing would make it. Counts the corrections that come out
right, those the user would be asked about, and the lines that a correction
made worse, which should be none.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from pipeline.book.corrections import _distance, _ratio, page_text

_HERE = Path(__file__).parent / "test_images"


def variants(image: np.ndarray) -> dict[str, np.ndarray]:
    h, w = image.shape[:2]
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), 0.4, 1)
    return {
        "smaller": cv2.resize(image, None, fx=0.96, fy=0.96,
                              interpolation=cv2.INTER_AREA),
        "turned": cv2.warpAffine(image, turn, (w, h),
                                 borderValue=(255, 255, 255)),
    }


def main(pages_dir: Path, truth_dir: Path) -> None:
    from pipeline.registry import get_tool
    from store.cache import load_image
    read = get_tool("ocr", "ppocr_tool")["run_ocr"]
    counts: dict[tuple, Counter] = {}
    for truth_file in sorted(truth_dir.glob("*.txt")):
        if ".index" in truth_file.name:
            continue
        truth = [" ".join(line.split()) for line in
                 truth_file.read_text("utf-8").splitlines() if line.strip()]
        image = load_image(pages_dir / f"{truth_file.stem}.png")
        first = page_text(read(image, {}), [])
        fixes = []
        for i, line in enumerate(first.raw):
            says = max(truth, key=lambda t: _ratio(line, t))
            if line != says and _ratio(line, says) > 0.8:
                fixes.append({"read": line, "text": says, "line": i})
        for name, changed in variants(image).items():
            ocr = read(changed, {})
            for by_user in (False, True):
                made = [{**fix, "by_user": by_user} for fix in fixes]
                page = page_text(ocr, made)
                count = counts.setdefault((name, by_user), Counter())
                count["corrections"] += len(made)
                count["asked"] += len(page.doubtful)
                for at, fix in page.used.items():
                    before = _distance(page.raw[at], fix["text"])
                    after = _distance(page.lines[at], fix["text"])
                    count["right" if not after else "better or same"
                          if after <= before else "WORSE"] += 1
                    if after > before:
                        print(f"{truth_file.stem}: {page.raw[at]!r} became "
                              f"{page.lines[at]!r}, should be {fix['text']!r}")
    for (name, by_user), count in counts.items():
        print(f"{name:8} {'user ' if by_user else 'agent'} {dict(count)}")


if __name__ == "__main__":
    main(*(map(Path, sys.argv[1:3]) if len(sys.argv) > 2
           else (_HERE / "ocr_pages", _HERE / "ocr_truth")))
