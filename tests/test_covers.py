"""Covers keep their colour and design; every other page is still cleaned."""
from __future__ import annotations

import numpy as np
import pytest

from config import DEFAULT_STAGE_CONFIGS
from tests.test_crop import make_held_page

COVER = np.full((1400, 950, 3), (30, 60, 140), dtype=np.uint8)
COVER[300:380, 150:800] = (250, 220, 40)
DARK_COVER = np.full((1400, 950, 3), 40, dtype=np.uint8)


def _text_page():
    return make_held_page((235, 235, 235))[0]


@pytest.fixture
def book(tmp_path):
    from PIL import Image
    for name in ("a", "b", "c"):
        Image.fromarray(COVER).save(tmp_path / f"{name}.png")
    return tmp_path


def _run(image, path, overrides=None):
    from pipeline.runner import process_page
    from store.cache import ImageCache
    cache = path.parent / ".unshelve"
    transforms = process_page(image, DEFAULT_STAGE_CONFIGS, str(path), cache,
                              path.name, overrides=overrides)
    cache = ImageCache(cache)
    return transforms, cache.load_image(cache.processed_path(path.name))


@pytest.mark.parametrize("image,cover", [
    (COVER, True), (DARK_COVER, True), (_text_page(), False),
    # A hand and the scanner bed make a scan wider than a book
    (np.hstack([COVER, COVER]), False),
])
def test_looks_like_cover(image, cover):
    from pipeline.book.covers import looks_like_cover
    assert looks_like_cover(image) is cover


def test_only_the_outer_scans_can_be_covers(book):
    from pipeline.book.covers import is_outer_scan
    assert [is_outer_scan(book / f"{n}.png") for n in "abc"] \
        == [True, False, True]
    assert not is_outer_scan(None)


def test_cover_stays_whole_and_in_colour(book):
    transforms, final = _run(COVER, book / "a.png")
    assert transforms["crop"]["params"]["cover"]
    h, w = final.shape[:2]
    assert w / h == pytest.approx(950 / 1400, abs=0.01)
    assert np.abs(final[h // 2, w // 2].astype(int) - (30, 60, 140)).max() < 8


def test_inner_scan_is_never_a_cover(book):
    transforms, _ = _run(COVER, book / "b.png")
    assert not transforms["crop"]["params"].get("cover")


def test_ordinary_first_page_is_cleaned(book):
    transforms, final = _run(_text_page(), book / "a.png")
    assert not transforms["crop"]["params"].get("cover")
    assert (final == 255).all(axis=-1).mean() > 0.5     # paper is pure white


def test_another_crop_tool_on_the_page_means_no_cover(book):
    transforms, _ = _run(COVER, book / "a.png", {"crop": {
        "tool": "tight_text_crop", "tool_override": True}})
    assert not transforms["crop"]["params"].get("cover")


def test_cover_carries_no_page_number_or_size_reason():
    from pipeline.book.review import all_reasons
    page = {"index": 0, "page_number": {"status": "unknown"},
            "transforms": {"crop": {"params": {"cover": True},
                                    "confidence": None},
                           "scale": {"params": {"target_width_px": 100,
                                                "target_height_px": 100}}}}
    assert all_reasons(page, {"size": (2000, 3000), "place": {0: 0}}) == []


def test_a_number_on_a_cover_is_not_a_page_number(book):
    from callbacks.project_callbacks import _hydrate_from_cache
    from pipeline.book.page_numbers import page_number_entries
    from store.cache import ImageCache
    cache = ImageCache(book / ".unshelve")
    pages = [{"index": i, "filename": f"{n}.png"} for i, n in enumerate("abc")]
    for number, name in enumerate("abc", 1):
        cache.save_transforms(f"{name}.png", {"crop": {
            "tool_name": "cover_crop", "params": {"cover": name == "a"}}})
        cache.save_image(cache.stage_path(f"{name}.png", "crop"), COVER)
        cache.save_page_number(f"{name}.png", {"candidates": [
            {"number": number, "kind": "arabic", "confidence": 0.9}]})
    entries = page_number_entries(book, pages)
    assert [e["cover"] for e in entries] == [True, False, False]
    assert [e["number"] for e in entries] == [None, 2, 3]
    project = {"pages": pages}
    _hydrate_from_cache(project, cache)
    assert [p["page_number"]["number"] for p in pages] == [None, 2, 3]
