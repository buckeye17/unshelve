"""PDF page sizes and margins do what the Export window says."""
from __future__ import annotations

import numpy as np
import pytest
from pypdf import PdfReader


@pytest.fixture
def book(tmp_path):
    from store.cache import ImageCache
    cache = ImageCache(tmp_path / ".unshelve")
    pages = []
    for i in range(2):
        cache.save_processed(f"s{i}.png", np.full((600, 400, 3), 255, np.uint8))
        pages.append({"index": i, "filename": f"s{i}.png", "transforms": {
            "scale": {"params": {"target_width_px": 1800,
                                 "target_height_px": 2700}}}})
    return {"input_dir": str(tmp_path), "pages": pages}


def _export(book, tmp_path, **settings):
    from exporters.pdf_exporter import export_pdf
    out = tmp_path / "out.pdf"
    export_pdf(book, settings, out)
    page = PdfReader(str(out)).pages[0]
    mm = 25.4 / 72
    size = float(page.mediabox.width) * mm, float(page.mediabox.height) * mm
    return tuple(round(v, 1) for v in size), page.get_contents().get_data().decode()


@pytest.mark.parametrize("settings,size", [
    ({"page_size": "A4"}, (210.0, 297.0)),
    ({"page_size": "Letter"}, (215.9, 279.4)),
    ({"page_size": "Custom", "custom_width_mm": 150,
      "custom_height_mm": 220}, (150.0, 220.0)),
    ({"page_size": "Detected"}, (152.4, 228.6)),         # 1800 x 2700 at 300 DPI
    ({"page_size": "Detected", "margin_left": 5,
      "margin_top": 10}, (157.4, 238.6)),
])
def test_page_size(book, tmp_path, settings, size):
    assert _export(book, tmp_path, **settings)[0] == size


def _image_width_mm(content):
    line = next(l for l in content.splitlines() if " cm" in l)
    return float(line.replace("q", "").split()[0]) * 25.4 / 72


def test_margins_are_exact(book, tmp_path):
    sides = ("margin_left", "margin_right", "margin_top", "margin_bottom")
    base = {"page_size": "Custom", "custom_width_mm": 100, "custom_height_mm": 200}
    for margin in (0, 7):
        _, content = _export(book, tmp_path, **base, **dict.fromkeys(sides, margin))
        assert _image_width_mm(content) == pytest.approx(100 - 2 * margin, abs=.1)


@pytest.mark.parametrize("settings", [
    {"page_size": "Custom", "custom_width_mm": None, "custom_height_mm": 200},
    {"page_size": "A4", "margin_left": 120, "margin_right": 100},
])
def test_impossible_sizes_are_refused(book, tmp_path, settings):
    with pytest.raises(ValueError):
        _export(book, tmp_path, **settings)


def test_margin_of_zero_reaches_the_exporter(book, monkeypatch):
    """0 used to become 10 on the way from the Export window."""
    import exporters.pdf_exporter as exporter
    import runtime
    from callbacks.export_callbacks import cb_start_export_pdf
    seen = {}
    monkeypatch.setattr(runtime, "submit_export", lambda fn: fn())
    monkeypatch.setattr(exporter, "export_pdf",
                        lambda project, settings, path: seen.update(settings))
    cb_start_export_pdf(1, book, None, "Custom", 120, 180, 0, None, 3, 0,
                        "Colour", 85, False)
    assert [seen[f"margin_{s}"] for s in ("top", "bottom", "left", "right")] \
        == [0, 0, 3, 0]
    assert seen["include_ocr_layer"] is False
    assert (seen["custom_width_mm"], seen["custom_height_mm"]) == (120, 180)


def test_unreadable_pages_are_named(book, tmp_path):
    """A missing page used to be left out silently, and a damaged one to
    break the export off."""
    from exporters.pdf_exporter import export_pdf
    (tmp_path / "damaged.jpg").write_bytes(b"not an image")
    for name in ("damaged.jpg", "gone.jpg"):
        book["pages"].append({"index": len(book["pages"]), "filename": name,
                              "transforms": {}})
    out = tmp_path / "out.pdf"
    warning = export_pdf(book, {}, out).warning
    assert len(PdfReader(str(out)).pages) == 2
    assert "2 page(s) could not be read" in warning and "3, 4" in warning
    book["pages"] = book["pages"][2:]
    with pytest.raises(ValueError):
        export_pdf(book, {}, out)
