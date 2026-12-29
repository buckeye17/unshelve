"""PDF page sizes and margins do what the settings say."""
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


def test_the_users_settings_reach_the_exporter(book, tmp_path, monkeypatch):
    """0 is a margin too."""
    import exporters.pdf_exporter as exporter
    from agent import preferences
    from exporters.run import export_book
    seen = {}
    monkeypatch.setenv("UNSHELVE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(exporter, "export_pdf",
                        lambda project, settings, path: seen.update(settings))
    for page in book["pages"]:      # the export opens the book from disk
        (tmp_path / page["filename"]).write_bytes(b"")
    for name, value in {"page_size": "Custom", "custom_width_mm": 120,
                        "custom_height_mm": 180, "margin_top": 0,
                        "margin_bottom": None, "margin_left": 3,
                        "include_ocr_layer": False}.items():
        preferences.set_file("pdf", name, value)
    export_book(tmp_path, "pdf", preferences.files("pdf"))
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


# ── Page images ───────────────────────────────────────────────────────────────

def _page_images(book, tmp_path, image, **settings):
    """The image as the PDF holds it: (compression, bytes, pixels)."""
    from exporters.pdf_exporter import export_pdf
    from store.cache import ImageCache
    ImageCache(tmp_path / ".unshelve").save_processed("s0.png", image)
    out = tmp_path / "out.pdf"
    export_pdf(book, settings, out)
    page = PdfReader(str(out)).pages[0]
    raw = page["/Resources"]["/XObject"].get_object()
    stored = next(iter(raw.values())).get_object()
    return (stored["/Filter"], len(stored._data),
            np.array(page.images[0].image.convert("RGB")))


def _text_page():
    """Black marks on white, more to the left than to the right."""
    rng = np.random.default_rng(1)
    page = np.full((600, 400, 3), 255, np.uint8)
    for y in range(40, 560, 12):
        for x in range(30, 300, 9):
            page[y:y + rng.integers(3, 9), x:x + rng.integers(2, 7)] = 0
    return page


@pytest.mark.parametrize("settings", [{}, {"lossless": True},
                                      {"colour_mode": "Greyscale"}])
def test_black_and_white_pages_are_stored_exactly_and_small(
        book, tmp_path, settings):
    page = _text_page()
    kind, size, pixels = _page_images(book, tmp_path, page, **settings)
    assert "/CCITTFaxDecode" in str(kind)
    assert (pixels == page).all()

    page[0, 0] = (254, 255, 255)        # no longer pure black and white
    assert size < _page_images(book, tmp_path, page)[1] / 4


@pytest.mark.parametrize("colour", [(255, 255, 0), (128, 128, 128)])
def test_pages_with_colour_or_grey_keep_it(book, tmp_path, colour):
    """Yellow highlighting has only the values 0 and 255, too."""
    page = _text_page()
    page[100:200, 320:390] = colour
    kind, _, pixels = _page_images(book, tmp_path, page)
    assert "/DCTDecode" in str(kind)
    assert abs(pixels[150, 355].astype(int) - colour).max() < 6
