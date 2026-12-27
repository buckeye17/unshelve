"""Can the text of real pages be found in an exported PDF?

Reads processed pages with one of the app's OCR tools, in its worker process,
exports them as a PDF and looks for the transcribed text in it:

    python -m tests.check_pdf_search <pages-dir> <truth-dir> <out-dir> [tool]

The tool defaults to the app's default. <pages-dir> and <truth-dir> are those
of tests/compare_ocr.py. Writes <out-dir>/<tool>.pdf, and one picture of each
page with the boxes a PDF viewer would highlight for a few common words.
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

_SAME = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-",
                       "–": "-"})
_HIGHLIGHT = ("the", "God", "faith", "that")


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_SAME))


def main(pages_dir: Path, truth_dir: Path, out_dir: Path,
         tool: str | None = None) -> None:
    import numpy as np
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    from callbacks.project_callbacks import _new_project
    from config import DEFAULT_PROJECT
    from exporters.pdf_exporter import export_pdf
    from pipeline.runner import recognise_text
    from store.cache import ImageCache

    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(pages_dir.glob("*.png"))
    with tempfile.TemporaryDirectory() as tmp:
        for image in images:
            shutil.copy(image, tmp)
        project = _new_project(
            tmp, [Path(tmp) / i.name for i in images]).to_dict()
        cache = ImageCache(Path(tmp) / ".unshelve")
        for image in images:
            cache.save_processed(image.name,
                                 np.array(Image.open(image).convert("RGB")))
        stage = next(c for c in project["stage_configs"] if c["stage"] == "ocr")
        stage.update(enabled=True, tool_name=tool or stage["tool_name"])
        tool = stage["tool_name"]
        error = recognise_text(tmp, project["pages"], project["stage_configs"])
        path, warning = export_pdf(
            project, DEFAULT_PROJECT["export_settings"]["pdf"],
            out_dir / f"{tool}.pdf")
    if error or warning:
        print(error, warning)

    lines_found = lines = phrases_found = phrases = 0
    missing = []
    doc = pdfium.PdfDocument(path)
    for i, image in enumerate(images):
        text_page = doc[i].get_textpage()
        truth = truth_dir / f"{image.stem}.txt"
        if truth.exists():
            body = _plain(text_page.get_text_range())
            for line in truth.read_text(encoding="utf-8").splitlines():
                line = _plain(line).strip().rstrip("-")
                if not line:
                    continue
                lines += 1
                lines_found += line in body
                words = line.split()
                for k in range(0, len(words) - 4, 5):
                    phrase = " ".join(words[k:k + 5])
                    phrases += 1
                    if phrase in body:
                        phrases_found += 1
                    else:
                        missing.append(f"{image.stem}: {phrase}")
        picture = doc[i].render(scale=2).to_pil().convert("RGB")
        draw, height = ImageDraw.Draw(picture), doc[i].get_height()
        for word in _HIGHLIGHT:
            search = text_page.search(word, match_case=True,
                                      match_whole_word=True)
            while hit := search.get_next():
                for r in range(text_page.count_rects(*hit)):
                    x0, y0, x1, y1 = text_page.get_rect(r)
                    draw.rectangle((2 * x0, 2 * (height - y1),
                                    2 * x1, 2 * (height - y0)), outline="red")
        picture.save(out_dir / f"{tool}-{image.stem}.png")
    (out_dir / f"{tool}-missing.txt").write_text("\n".join(missing),
                                                 encoding="utf-8")
    print(f"{tool}: {lines_found} of {lines} printed lines and "
          f"{phrases_found} of {phrases} five-word phrases found in the PDF")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:5])
