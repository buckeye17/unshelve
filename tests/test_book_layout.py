"""A book directory keeps its scans in jpgs/; the cache, project file and
exports live at the top level. A flat folder of images still works."""
from __future__ import annotations

from PIL import Image

from tests.test_cv_orientation import make_text_page


def test_images_dir_prefers_jpgs_subfolder(tmp_path):
    from config import images_dir
    (tmp_path / "jpgs").mkdir()
    assert images_dir(tmp_path) == tmp_path / "jpgs"


def test_images_dir_falls_back_to_flat_folder(tmp_path):
    from config import images_dir
    assert images_dir(tmp_path) == tmp_path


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
