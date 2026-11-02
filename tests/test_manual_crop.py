"""Manual crop tool: registry discovery, figure editing mode, and the
shape-relayout → crop-box mapping."""
from __future__ import annotations

import numpy as np
import pytest


# ── Tool ───────────────────────────────────────────────────────────────────────

def test_manual_crop_registered():
    from pipeline.registry import get_tool
    tool = get_tool("crop", "manual_crop")
    assert tool["display_name"] == "Manual Crop"
    assert [s["name"] for s in tool["result_schema"]] == ["crop_box"]


def test_manual_crop_compute_defaults_to_full_image():
    from pipeline.registry import get_tool
    tool = get_tool("crop", "manual_crop")
    img = np.full((100, 80, 3), 200, dtype=np.uint8)
    res = tool["compute"](img, {})
    assert res["params"]["crop_box"] == [0, 0, 80, 100]
    assert res["params"]["page_box"] == [0, 0, 80, 100]
    assert res["params"]["image_size"] == [80, 100]
    assert tool["apply"](img, res).shape == img.shape


def test_manual_crop_apply_crops_and_clamps():
    from pipeline.registry import get_tool
    tool = get_tool("crop", "manual_crop")
    img = np.full((100, 80, 3), 200, dtype=np.uint8)
    res = tool["compute"](img, {})
    res["params"]["crop_box"] = [10, 20, 200, 90]   # right beyond width
    assert tool["apply"](img, res).shape == (70, 70, 3)


# ── Figure editing mode ────────────────────────────────────────────────────────

def _tiny_png_src(w: int = 8, h: int = 12) -> str:
    import base64, io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 200, 200)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_build_figure_manual_mode_adds_editable_shape():
    from callbacks.editor_callbacks import _build_figure
    fig = _build_figure(_tiny_png_src(), crop_box=[1, 2, 6, 10],
                        manual_crop=True)
    assert fig.layout.dragmode == "drawrect"
    assert fig.layout.meta == {"manual_crop": True, "img_w": 8, "img_h": 12}
    (shape,) = fig.layout.shapes
    assert shape.editable
    # Figure y runs bottom-up: top=2 → y1=h-2=10, bottom=10 → y0=2
    assert (shape.x0, shape.y0, shape.x1, shape.y1) == (1, 2, 6, 10)


def test_build_figure_normal_mode_has_no_shape():
    from callbacks.editor_callbacks import _build_figure
    fig = _build_figure(_tiny_png_src())
    assert fig.layout.dragmode == "pan"
    assert not fig.layout.shapes
    assert fig.layout.meta is None


# ── Relayout parsing ───────────────────────────────────────────────────────────

_FIGURE = {"layout": {
    "meta": {"manual_crop": True, "img_w": 800, "img_h": 1000},
    "shapes": [{"type": "rect", "x0": 100, "x1": 700, "y0": 200, "y1": 900}],
}}


def _box(relayout, figure=_FIGURE):
    from callbacks.editor_callbacks import _shape_to_box
    return _shape_to_box(relayout, figure)


def test_new_shape_drawn():
    relayout = {"shapes": [{"type": "rect",
                            "x0": 100.4, "x1": 700.2, "y0": 200.0, "y1": 900.0}]}
    # y0=200 → bottom = 1000-200 = 800; y1=900 → top = 100
    assert _box(relayout) == [100, 100, 700, 800]


def test_new_shape_reversed_corners_normalised():
    relayout = {"shapes": [{"x0": 700, "x1": 100, "y0": 900, "y1": 200}]}
    assert _box(relayout) == [100, 100, 700, 800]


def test_second_shape_wins():
    relayout = {"shapes": [{"x0": 0, "x1": 10, "y0": 0, "y1": 10},
                           {"x0": 100, "x1": 700, "y0": 200, "y1": 900}]}
    assert _box(relayout) == [100, 100, 700, 800]


def test_shape_erased_resets_to_full_image():
    assert _box({"shapes": []}) == [0, 0, 800, 1000]


def test_edge_drag_merges_with_existing_shape():
    # Dragging one edge reports only the changed coords; the rest come from
    # the figure's current shape (x0=100, x1=700, y0=200, y1=900).
    relayout = {"shapes[0].x1": 650.7}
    assert _box(relayout) == [100, 100, 651, 800]


def test_full_shape_edit():
    relayout = {"shapes[0].x0": 50, "shapes[0].x1": 750,
                "shapes[0].y0": 100, "shapes[0].y1": 950}
    assert _box(relayout) == [50, 50, 750, 900]


def test_out_of_range_drag_is_clamped():
    relayout = {"shapes[0].x0": -40, "shapes[0].y1": 1200}
    assert _box(relayout) == [0, 0, 700, 800]


def test_zoom_pan_relayout_ignored():
    assert _box({"xaxis.range[0]": 12.5, "xaxis.range[1]": 600}) is None
    assert _box({"autosize": True}) is None
    assert _box({"dragmode": "pan"}) is None


def test_non_manual_figure_ignored():
    fig = {"layout": {"shapes": [{"x0": 0, "x1": 5, "y0": 0, "y1": 5}]}}
    assert _box({"shapes[0].x1": 4}, fig) is None


def test_degenerate_box_rejected():
    relayout = {"shapes": [{"x0": 100, "x1": 100.6, "y0": 200, "y1": 900}]}
    assert _box(relayout) is None


# ── End-to-end: drawn box reapplied through the pipeline ───────────────────────

def test_manual_crop_override_reapplies(tmp_path):
    from PIL import Image
    from pipeline.runner import process_page, reapply_page_with_override
    from store.cache import load_image

    canvas = np.full((400, 300, 3), 230, dtype=np.uint8)
    canvas[60:65, 30:170] = 30
    filename = "scan_000.png"
    Image.fromarray(canvas).save(tmp_path / filename)

    stage_configs = [
        {"stage": "crop", "tool_name": "manual_crop", "params": {}, "enabled": True},
    ]
    raw = load_image(tmp_path / filename)
    results = process_page(raw, stage_configs,
                           file_path=str(tmp_path / filename),
                           cache_dir=tmp_path / ".unshelve", filename=filename)
    assert results["crop"]["params"]["crop_box"] == [0, 0, 300, 400]

    transforms = {"crop": {"tool": "manual_crop",
                           "params": results["crop"]["params"],
                           "confidence": None, "manual_override": False}}
    out = reapply_page_with_override(
        tmp_path, filename, stage_configs, transforms,
        "crop", {"crop_box": [20, 50, 280, 350]},
    )
    assert out["crop"]["params"]["crop_box"] == [20, 50, 280, 350]
    assert out["crop"]["manual_override"] is True

    from store.cache import ImageCache
    cache = ImageCache(tmp_path / ".unshelve")
    cropped = cache.load_image(cache.processed_path(filename))
    assert cropped.shape[:2] == (300, 260)
