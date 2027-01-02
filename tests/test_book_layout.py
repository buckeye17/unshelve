"""A book directory keeps its scans in jpgs/; the cache, project file and
exports live at the top level. A flat folder of images still works."""
from __future__ import annotations

from PIL import Image

from tests.test_cv_orientation import make_text_page


def test_images_dir_prefers_jpgs_subfolder(tmp_path):
    from config import images_dir
    (tmp_path / "jpgs").mkdir()
    assert images_dir(tmp_path) == tmp_path / "jpgs"


def test_a_rescan_is_used_in_place_of_the_scan(tmp_path):
    from config import scan_path
    from pipeline.book.covers import is_outer_scan
    from store.book import find_scans
    scans, again = tmp_path / "jpgs", tmp_path / "jpgs" / "rescans"
    again.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "b.png", "c.jpg", "d.jpg"):
        (scans / name).touch()
    for name in ("b.png", "c.PNG", "bb.jpg", "notes.txt"):
        (again / name).touch()
    assert scan_path(tmp_path, "a.jpg") == scans / "a.jpg"
    assert scan_path(tmp_path, "b.jpg") == scans / "b.jpg"     # another page
    assert scan_path(tmp_path, "b.png") == again / "b.png"
    assert scan_path(tmp_path, "c.jpg") == again / "c.PNG"
    assert scan_path(tmp_path, "bb.jpg") == again / "bb.jpg"
    # One for each page, with the page's name
    assert [f.name for f in find_scans(tmp_path)] \
        == ["a.jpg", "b.jpg", "b.png", "bb.jpg", "c.jpg", "d.jpg"]
    # Only the ends of the book can be covers, not those of rescans
    (again / "d.png").touch()
    assert [is_outer_scan(again / name) for name in ("b.png", "d.png")] \
        == [False, True]


def test_images_dir_falls_back_to_flat_folder(tmp_path):
    from config import images_dir
    assert images_dir(tmp_path) == tmp_path


def test_batch_cache_writes_only_crop_stage_image(tmp_path):
    """Batch runs skip the intermediate stage PNGs (tens of GB per book on a
    network drive): only the crop image (page-number pass input), processed
    image and thumbnail are written."""
    from pipeline.runner import process_page

    cache_dir = tmp_path / ".unshelve"
    page = make_text_page(width=400, height=300, word_len=(40, 90))
    configs = [
        {"stage": "deskew", "tool_name": "hough_deskew", "params": {}, "enabled": True},
        {"stage": "crop", "tool_name": "tight_text_crop", "params": {}, "enabled": True},
        {"stage": "enhance", "tool_name": "clahe_enhance", "params": {}, "enabled": True},
    ]
    out = process_page(page, configs, cache_dir=cache_dir, filename="x.png",
                       cached_stages=("crop",))

    assert set(out) == {"deskew", "crop", "enhance"}
    assert (cache_dir / "x_crop.png").exists()
    assert (cache_dir / "x_processed.png").exists()
    assert (cache_dir / "x_thumb.jpg").exists()
    assert not (cache_dir / "x_deskew.png").exists()
    assert not (cache_dir / "x_enhance.png").exists()


def test_reapply_reads_jpgs_and_caches_at_top_level(tmp_path):
    """Processing a page of a book-layout project reads the scan from jpgs/
    and writes every cache file to <book>/.unshelve/."""
    from pipeline.runner import reapply_page_with_override

    book = tmp_path / "My Book"
    (book / "jpgs").mkdir(parents=True)
    page = make_text_page(width=400, height=300, word_len=(40, 90))
    Image.fromarray(page).save(book / "jpgs" / "image00001.png")

    configs = [{"stage": "crop", "tool_name": "tight_text_crop",
                "params": {}, "enabled": True}]
    out = reapply_page_with_override(
        book, "image00001.png", configs, {}, "crop", None)

    assert "crop" in out and out["crop"]["params"].get("crop_box")
    cache_dir = book / ".unshelve"
    assert (cache_dir / "image00001_processed.png").exists()
    assert (cache_dir / "image00001_crop.png").exists()
    assert not (book / "jpgs" / ".unshelve").exists()
