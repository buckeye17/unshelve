"""Book-level margin normalisation: design derivation, per-page pads, the
normalisation plan, and the tail re-render (pipeline.book.margins)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from pipeline.book.margins import (book_design, designs_close,
                                   normalization_plan, pads_close,
                                   pads_for_page, renormalize_page)


def _tf(cb, pb, pad=None, manual=False):
    """Cached transforms for one page (ToolResult format, as batch runs
    write them)."""
    tf = {"crop": {"tool_name": "tight_text_crop",
                   "params": {"crop_box": list(cb), "page_box": list(pb),
                              "image_size": [2400, 3400]}}}
    if pad is not None:
        tf["margin"] = {"tool_name": "reconstruct_margins",
                        "params": {"pad_px": list(pad),
                                   "fill_rgb": [250, 250, 250]},
                        "manual_override": manual}
    return tf


def _book(n=8):
    """(filename, transforms) for a synthetic book: 2000×3000 paper,
    1500×2400 text with top gap 240 / bottom gap 360 (v_share 0.4),
    ±2 px jitter."""
    pages = []
    for i in range(n):
        j = (-2, 0, 2)[i % 3]
        pb = [100, 100, 2100 + j, 3100 + j]
        cb = [350 + j, 340, 1850 + j, 2740]
        pages.append((f"image{i:05d}.jpg", _tf(cb, pb)))
    return pages


def test_book_design_medians():
    design = book_design(_book())
    assert design["canvas"] == [2000, 3000]
    assert design["text_w"] == 1500 and design["text_h"] == 2400
    assert design["v_share"] == pytest.approx(0.4, abs=0.01)


def test_book_design_ignores_blank_and_needs_enough_pages():
    pages = _book()
    # Blank-cropped pages (crop == paper) contribute nothing
    pages.append(("blank.jpg", _tf([100, 100, 2100, 3100],
                                   [100, 100, 2100, 3100])))
    assert book_design(pages)["canvas"] == [2000, 3000]
    assert book_design(pages[:3]) is None   # too few contributors


def test_pads_full_page_lands_on_book_canvas():
    design = book_design(_book())
    pad = pads_for_page(design, _tf([350, 340, 1850, 2740],
                                    [100, 100, 2100, 3100])["crop"]["params"])
    l, t, r, b = pad
    assert l + 1500 + r == 2000 and l == r         # centred horizontally
    assert t + 2400 + b == 3000
    assert t == pytest.approx(0.4 * 600, abs=1)    # book vertical share


def test_pads_short_page_keeps_own_vertical_placement():
    design = book_design(_book())
    # Chapter end: 800-tall text at the very top of its page
    crop = _tf([350, 150, 1850, 950], [100, 100, 2100, 3100])["crop"]["params"]
    l, t, r, b = pads_for_page(design, crop)
    own_share = 50 / (50 + 2150)
    assert t == pytest.approx(own_share * (3000 - 800), abs=1)
    assert t + 800 + b == 3000


def test_pads_narrow_block_centred_and_oversize_never_cropped():
    design = book_design(_book())
    narrow = _tf([700, 1400, 1500, 1700], [100, 100, 2100, 3100])
    l, t, r, b = pads_for_page(design, narrow["crop"]["params"])
    assert l == r == (2000 - 800) // 2
    # A failed crop wider than the canvas gets zero pads, not negative ones
    over = _tf([0, 340, 2200, 2740], [0, 100, 2200, 3100])
    l, t, r, b = pads_for_page(design, over["crop"]["params"])
    assert l == 0 and r == 0


def test_pads_blank_page_centred_on_clean_canvas():
    design = book_design(_book())
    blank = _tf([120, 110, 2060, 3050], [120, 110, 2060, 3050])
    l, t, r, b = pads_for_page(design, blank["crop"]["params"])
    assert l + 1940 + r == 2000 and abs(l - r) <= 1
    assert t + 2940 + b == 3000 and abs(t - b) <= 1


def test_designs_close_tolerates_jitter_only():
    d = book_design(_book())
    assert designs_close(d, {**d, "canvas": [d["canvas"][0] + 2,
                                             d["canvas"][1]]})
    assert not designs_close(d, {**d, "canvas": [d["canvas"][0] + 30,
                                                 d["canvas"][1]]})
    assert not designs_close(d, None)


def test_normalization_plan_selection():
    design_probe = book_design(_book(6))
    pages, page_tf = [], []
    for i, (fname, tf) in enumerate(_book(6)):
        crop = tf["crop"]["params"]
        on_target = pads_for_page(design_probe, crop)
        if i == 0:
            tf = _tf(crop["crop_box"], crop["page_box"], pad=[9, 9, 9, 9])
        elif i == 1:   # manual margins are never touched
            tf = _tf(crop["crop_box"], crop["page_box"], pad=[9, 9, 9, 9],
                     manual=True)
        elif i == 2:   # already on the design: nothing to do
            tf = _tf(crop["crop_box"], crop["page_box"], pad=on_target)
        # i >= 3: margin stage never ran (no pads)
        page_tf.append(({"index": i, "filename": fname}, tf))

    design, todo = normalization_plan(page_tf, stage_configs=[])
    assert design == design_probe
    assert [(i, f) for i, f, _pad in todo] == [(0, "image00000.jpg")]

    # A stored design that only drifted by jitter is reused verbatim
    stored = {**design_probe, "canvas": [design_probe["canvas"][0] + 1,
                                         design_probe["canvas"][1]]}
    cfgs = [{"stage": "margin", "tool_name": "reconstruct_margins",
             "params": {"book_design": stored}, "enabled": True}]
    design, _ = normalization_plan(page_tf, cfgs)
    assert design == stored


def test_compute_honours_book_design():
    from pipeline.stages.margin.reconstruct_margins import compute
    design = book_design(_book())
    image = np.full((2400, 1500, 3), 245, dtype=np.uint8)
    result = compute(image, {
        "book_design": design,
        "prior_transforms": {"crop": _tf([350, 340, 1850, 2740],
                                         [100, 100, 2100, 3100])
                             ["crop"]["params"]},
    })
    pad = result["params"]["pad_px"]
    assert pads_close(pad, pads_for_page(
        design, _tf([350, 340, 1850, 2740],
                    [100, 100, 2100, 3100])["crop"]["params"]), tol=1)
    # Without geometry the normal per-page logic still runs
    result = compute(image, {"book_design": design, "prior_transforms": {}})
    assert "pad_px" in result["params"]


# ── Tail re-render ─────────────────────────────────────────────────────────────

def _mini_book_page(tmp_path, with_crop_cache=True):
    """A one-page book on disk: raw scan, cached transforms, optionally the
    cached crop image. Returns (input_dir, crop_w, crop_h)."""
    from store.cache import ImageCache

    raw = np.full((300, 200, 3), 240, dtype=np.uint8)
    raw[100:200, 60:140] = 30                     # the "text"
    Image.fromarray(raw).save(tmp_path / "page0001.jpg")

    cache = ImageCache(tmp_path / ".unshelve")
    cb, pb = [60, 100, 140, 200], [10, 10, 190, 290]
    if with_crop_cache:
        cache.save_image(cache.stage_path("page0001.jpg", "crop"),
                         raw[cb[1]:cb[3], cb[0]:cb[2]])
    cache.save_transforms("page0001.jpg", {
        "crop": {"stage": "crop", "tool_name": "tight_text_crop",
                 "params": {"crop_box": cb, "page_box": pb,
                            "image_size": [200, 300]}},
        "enhance": {"stage": "enhance", "tool_name": "clahe_enhance",
                    "params": {"clip_limit": 2.0, "tile_grid_size": 8}},
        "margin": {"stage": "margin", "tool_name": "reconstruct_margins",
                   "params": {"pad_px": [1, 2, 3, 4],
                              "fill_rgb": [240, 240, 240]}},
    })
    return tmp_path, cb[2] - cb[0], cb[3] - cb[1]


@pytest.mark.parametrize("with_crop_cache", [True, False])
def test_renormalize_page_rerenders_tail(tmp_path, with_crop_cache):
    from store.cache import ImageCache

    input_dir, tw, th = _mini_book_page(tmp_path, with_crop_cache)
    out = renormalize_page(input_dir, "page0001.jpg", [20, 30, 20, 30],
                           stage_configs=[])
    assert out["pad_px"] == [20, 30, 20, 30]
    assert out["size"] == [tw + 40, th + 60]

    cache = ImageCache(input_dir / ".unshelve")
    processed = cache.load_image(cache.processed_path("page0001.jpg"))
    assert processed.shape[:2] == (th + 60, tw + 40)
    assert cache.thumb_path("page0001.jpg").exists()
    tf = json.loads(cache.transforms_path("page0001.jpg")
                    .read_text(encoding="utf-8"))
    assert tf["margin"]["params"]["pad_px"] == [20, 30, 20, 30]


def test_renormalize_page_recomputes_scale_target(tmp_path):
    from store.cache import ImageCache

    input_dir, tw, th = _mini_book_page(tmp_path)
    cache = ImageCache(input_dir / ".unshelve")
    tf = cache.load_transforms("page0001.jpg")
    tf["scale"] = {"stage": "scale", "tool_name": "uniform_scale",
                   "params": {"scale_factor": 1.0,
                              "target_width_px": 84, "target_height_px": 104}}
    cache.save_transforms("page0001.jpg", tf)

    out = renormalize_page(input_dir, "page0001.jpg", [20, 30, 20, 30],
                           stage_configs=[{"stage": "scale",
                                           "tool_name": "uniform_scale",
                                           "params": {}, "enabled": True}])
    # Old target (from the old canvas) must not be replayed: the target is
    # recomputed from the new canvas (A4-fit default keeps aspect).
    w, h = out["size"]
    assert (w, h) != (84, 104)
    assert w / h == pytest.approx((tw + 40) / (th + 60), abs=0.01)
    assert out["scale_params"]["target_width_px"] == w


def test_page_number_beside_the_text_does_not_shift_it():
    """A number in the outer margin widens the crop box on one side only.
    The text itself must stay centred, on left and right pages alike."""
    from pipeline.book.margins import book_design, pads_for_page

    def crop(box, column_x):
        return {"crop_box": box, "column_x": column_x,
                "page_box": [0, 0, 1800, 2800], "image_size": [1800, 2800]}

    left = crop([200, 150, 1600, 2600], [300, 1600])     # number on the left
    right = crop([200, 150, 1600, 2600], [200, 1500])    # number on the right
    none = crop([250, 150, 1550, 2600], [250, 1550])
    design = book_design([(f"p{i}.jpg", {"crop": {"params": c}})
                          for i, c in enumerate([left, right, none] * 3)])
    assert design["text_w"] == 1300
    for c in (left, right, none):
        pad = pads_for_page(design, c)
        assert pad[0] + (c["column_x"][0] - c["crop_box"][0]) == 250
        assert pad[0] + pad[2] + c["crop_box"][2] - c["crop_box"][0] == 1800

    # A manual box inside the recorded column falls back to the box
    narrow = crop([1650, 150, 1750, 2600], [300, 1600])
    assert pads_for_page(design, narrow)[0] == 850
