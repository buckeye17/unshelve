"""The Manual Crop tool."""
from __future__ import annotations

import numpy as np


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
