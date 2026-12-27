"""Compare OCR engines on processed pages against hand-made transcriptions.

Reading and scoring are separate, because the engines on trial live in an
environment of their own and the scoring uses the app's reading order:

    python -m tests.compare_ocr read easyocr <pages-dir> <out-dir>
    python -m tests.compare_ocr score <pages-dir> <truth-dir> <out-dir>

<pages-dir> holds page images (*.png), <truth-dir> a .txt per page with one
printed line per line. A page of numbers in columns goes in <page>.index.txt
and is scored on how many of its entries were read, in any order. "read" writes <out-dir>/<engine>.json. Read one engine
at a time: running them together spoils the timings.
"""
from __future__ import annotations
import argparse
import json
import re
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np


# ── Reading ───────────────────────────────────────────────────────────────────

def _easyocr():
    """The app's own tool, with its settings."""
    from pipeline.stages.ocr.easyocr_tool import run_ocr

    def read(image):
        return [{"bbox": list(w["bbox"]), "text": w["text"]}
                for w in run_ocr(image, {})["words"] or []]
    return read


def _rapidocr(max_side: int):
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
    params = {"Global.return_word_box": True, "Global.max_side_len": max_side,
              "Global.use_cls": False, "Global.log_level": "error",
              "EngineConfig.torch.use_cuda": True}
    for part in ("Det", "Rec"):
        params |= {f"{part}.engine_type": EngineType.TORCH,
                   f"{part}.ocr_version": OCRVersion.PPOCRV6,
                   f"{part}.model_type": ModelType.MEDIUM}
    engine = RapidOCR(params=params)

    def read(image):
        out = engine(image[..., ::-1].copy())
        words = []
        for line in out.word_results or []:
            for text, _score, box in line:
                if box is None or not text.strip():
                    continue
                xs, ys = zip(*box)
                words.append({"bbox": [int(min(xs)), int(min(ys)),
                                       int(max(xs)), int(max(ys))],
                              "text": text.strip()})
        read.lines = list(out.txts or [])
        return words
    return read


def _doctr(recogniser: str):
    from doctr.models import ocr_predictor
    model = ocr_predictor("fast_base", recogniser, pretrained=True).cuda()

    def read(image):
        h, w = image.shape[:2]
        words = []
        for block in model([image]).pages[0].blocks:
            for line in block.lines:
                for word in line.words:
                    (x0, y0), (x1, y1) = word.geometry
                    words.append({"bbox": [int(x0 * w), int(y0 * h),
                                           int(x1 * w), int(y1 * h)],
                                  "text": word.value})
        return words
    return read


ENGINES = {
    "easyocr": _easyocr,
    "ppocrv6": lambda: _rapidocr(2000),        # RapidOCR's default page size
    "ppocrv6-full": lambda: _rapidocr(4000),   # pages at their full size
    "doctr-parseq": lambda: _doctr("parseq"),
    "doctr-crnn": lambda: _doctr("crnn_vgg16_bn"),
}


def load_page(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def read_pages(engine: str, pages_dir: Path, out_dir: Path) -> None:
    paths = sorted(pages_dir.glob("*.png"))
    read = ENGINES[engine]()
    read(load_page(paths[0]))           # the first page pays for warming up
    result = {}
    for path in paths:
        image = load_page(path)
        times = []
        for _ in range(2):
            start = time.perf_counter()
            words = read(image)
            times.append(time.perf_counter() - start)
        result[path.stem] = {"words": words, "seconds": min(times),
                             "lines": getattr(read, "lines", None)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{engine}.json").write_text(json.dumps(result), encoding="utf-8")
    print(f"{engine}: {sum(r['seconds'] for r in result.values()) / len(result):.2f}"
          f" s/page over {len(result)} pages")


# ── Scoring ───────────────────────────────────────────────────────────────────

_SAME = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-",
                       "–": "-", "‐": "-", "‑": "-", "′": "'", "″": '"'})


def plain(text: str) -> str:
    """Text as compared: curly and straight quotes, and all dashes, count as
    the same, and so do all runs of white space."""
    text = unicodedata.normalize("NFKC", text.translate(_SAME))
    text = re.sub(r"\s*-\s*", "-", text)         # spacing round dashes varies
    text = re.sub(r"\.(\s*\.)+", "...", text)    # and inside an ellipsis
    return re.sub(r"\s+", " ", text).strip()


def page_text(words: list[dict]) -> str:
    """The words in the app's reading order, every printed line kept."""
    from pipeline.stages.ocr.text_layout import order_lines
    return "\n".join(" ".join(w["text"] for w in line)
                     for column in order_lines(words) for line in column)


def misplaced_sides(words: list[dict], image: np.ndarray) -> tuple[int, int]:
    """(word-box sides well inside a letter, sides looked at). A side counts
    when the nearest white gap in its line is more than 10 pixels away, which
    is about half a letter at 300 dpi."""
    ink = image.min(axis=2) < 128
    off = total = 0
    for word in words:
        x0, y0, x1, y1 = word["bbox"]
        if sum(c.isalnum() for c in word["text"]) < 2:
            continue
        # The middle of the line: tails of neighbouring lines stay out of it
        h = y1 - y0
        white = ~ink[max(0, y0 + h // 5):max(0, y1 - h // 5)].any(axis=0)
        for x in (x0, x1):
            total += 1
            off += not white[max(0, x - 10):x + 11].any()
    return off, total


def compare(truth: str, read: str) -> dict:
    from rapidfuzz.distance import Levenshtein
    a, b = plain(truth), plain(read)
    joined = split = 0
    for op in Levenshtein.editops(a, b):
        if op.tag == "delete" and a[op.src_pos] == " ":
            joined += 1
        elif op.tag == "insert" and b[op.dest_pos] == " ":
            split += 1
    want, got = a.split(), b.split()
    return {"chars": len(a), "errors": Levenshtein.distance(a, b),
            "letters": Levenshtein.distance(a.replace(" ", ""), b.replace(" ", "")),
            "joined": joined, "split": split, "words": len(want),
            "word_errors": Levenshtein.distance(want, got)}


_ENTRY = re.compile(r"\d+(?::\d+)?(?:-\d+)?f?|[A-Z]+")


def entries_found(truth: str, read: str) -> tuple[int, int]:
    """(index entries read, entries printed), whatever their order."""
    want, got = (Counter(_ENTRY.findall(plain(t))) for t in (truth, read))
    return (want & got).total(), want.total()


def score(pages_dir: Path, truth_dir: Path, out_dir: Path) -> None:
    truths = {p.stem: p.read_text(encoding="utf-8")
              for p in sorted(truth_dir.glob("*.txt"))}
    indexes = {n.removesuffix(".index"): truths.pop(n)
               for n in list(truths) if n.endswith(".index")}
    images = {name: load_page(pages_dir / f"{name}.png") for name in truths}
    rows, per_page = [], {}
    for path in sorted(out_dir.glob("*.json")):
        pages = json.loads(path.read_text(encoding="utf-8"))
        total: dict[str, int] = {}
        cut = sides = 0
        for name, truth in truths.items():
            words = pages[name]["words"]
            result = compare(truth, page_text(words))
            per_page.setdefault(name, {})[path.stem] = \
                100 * result["errors"] / result["chars"]
            for key, value in result.items():
                total[key] = total.get(key, 0) + value
            c, s = misplaced_sides(words, images[name])
            cut, sides = cut + c, sides + s
        rows.append((path.stem, 100 * total["errors"] / total["chars"],
                     100 * total["letters"] / total["chars"],
                     100 * total["word_errors"] / total["words"],
                     total["joined"], total["split"], 100 * cut / max(1, sides),
                     statistics.mean(pages[n]["seconds"] for n in truths)))
    print(f"{len(truths)} pages, {total['words']} words, {total['chars']} characters\n")
    print(f"{'engine':17}{'char err%':>10}{'letters%':>10}{'word err%':>10}"
          f"{'joined':>8}{'split':>7}{'box off%':>12}{'s/page':>8}")
    for r in sorted(rows, key=lambda r: r[1]):
        print(f"{r[0]:17}{r[1]:10.2f}{r[2]:10.2f}{r[3]:10.2f}{r[4]:8}{r[5]:7}"
              f"{r[6]:12.1f}{r[7]:8.2f}")
    names = [r[0] for r in sorted(rows, key=lambda r: r[1])]
    print("\nCharacter errors % by page\n" + " " * 34
          + "".join(f"{n:>17}" for n in names))
    for page, by_engine in per_page.items():
        print(f"{page[:33]:34}" + "".join(f"{by_engine[n]:17.2f}" for n in names))
    for page, truth in indexes.items():
        print(f"\n{page}: index entries read")
        for name in names:
            pages = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
            found, printed = entries_found(truth, page_text(pages[page]["words"]))
            print(f"  {name:17}{found:5} of {printed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    read = sub.add_parser("read")
    read.add_argument("engine", choices=ENGINES)
    read.add_argument("pages", type=Path)
    read.add_argument("out", type=Path)
    scoring = sub.add_parser("score")
    scoring.add_argument("pages", type=Path)
    scoring.add_argument("truth", type=Path)
    scoring.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "read":
        read_pages(args.engine, args.pages, args.out)
    else:
        score(args.pages, args.truth, args.out)


if __name__ == "__main__":
    main()
