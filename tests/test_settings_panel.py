"""Settings panel: project-wide default tools and manual values."""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PIL import Image

from tests.test_manual_override import _find_components


def test_collect_manual_params_groups_and_validates():
    """Blank inputs mean automatic; box params need every element filled."""
    from callbacks.settings_callbacks import _collect_manual_params

    states = [
        {"id": {"stage": "orientation", "param": "rotation_degrees"}, "value": -90},
        {"id": {"stage": "deskew", "param": "skew_angle_degrees"}, "value": ""},
        {"id": {"stage": "enhance", "param": "clip_limit"}, "value": 5},
        {"id": {"stage": "enhance", "param": "tile_grid_size"}, "value": None},
        # complete box
        {"id": {"stage": "crop", "param": "crop_box:0"}, "value": 10},
        {"id": {"stage": "crop", "param": "crop_box:1"}, "value": 20},
        {"id": {"stage": "crop", "param": "crop_box:2"}, "value": 200},
        {"id": {"stage": "crop", "param": "crop_box:3"}, "value": 300},
        # incomplete box (one element blank) → automatic
        {"id": {"stage": "scale", "param": "fake_box:0"}, "value": 1},
        {"id": {"stage": "scale", "param": "fake_box:1"}, "value": None},
    ]
    result = _collect_manual_params(states)
    assert result == {
        "orientation": {"rotation_degrees": -90},
        "enhance": {"clip_limit": 5},
        "crop": {"crop_box": [10, 20, 200, 300]},
    }


def test_process_page_applies_manual_default_params(tmp_path: Path):
    """A stage with manual_params applies them on every page and flags the
    transform as a manual override."""
    from config import DEFAULT_STAGE_CONFIGS
    from pipeline.runner import process_page
    from store.cache import load_image

    canvas = np.full((400, 300, 3), 200, dtype=np.uint8)
    canvas[60:65, 30:270] = 30
    filename = "scan.png"
    Image.fromarray(canvas).save(tmp_path / filename)

    configs = [dict(c) for c in DEFAULT_STAGE_CONFIGS]
    orientation = next(c for c in configs if c["stage"] == "orientation")
    orientation["manual_params"] = {"rotation_degrees": -90}
    # keep the test focused: only orientation enabled
    for c in configs:
        if c["stage"] != "orientation":
            c["enabled"] = False

    raw = load_image(tmp_path / filename)
    results = process_page(
        raw, configs,
        file_path=str(tmp_path / filename),
        cache_dir=tmp_path / ".unshelve",
        filename=filename,
    )

    entry = results["orientation"]
    assert entry["params"]["rotation_degrees"] == -90
    assert entry.get("manual_override") is True

    from store.cache import ImageCache
    cache = ImageCache(tmp_path / ".unshelve")
    processed = cache.load_image(cache.processed_path(filename))
    assert processed.shape[:2] == (300, 400)  # rotated


def test_settings_body_renders_tool_and_manual_inputs():
    """Every stage row has a tool selector; stages with result schemas also
    get manual-value inputs prefilled from manual_params."""
    import dash_mantine_components as dmc
    from config import DEFAULT_STAGE_CONFIGS, STAGE_ORDER
    from pipeline.registry import display_names_for_stage, get_tool
    from components.settings_panel import make_settings_body

    configs = [dict(c) for c in DEFAULT_STAGE_CONFIGS]
    next(c for c in configs if c["stage"] == "orientation")["manual_params"] = \
        {"rotation_degrees": 90}

    registry_names = {s: display_names_for_stage(s) for s in STAGE_ORDER}
    schemas = {i: get_tool(c["stage"], c["tool_name"]).get("result_schema", [])
               for i, c in enumerate(configs)}

    body = make_settings_body(configs, registry_names, schemas)
    root = type("N", (), {"children": body})()  # wrap list for traversal

    selects = _find_components(root, dmc.Select)
    assert len(selects) == len(configs)
    assert all(s.id["type"] == "settings-tool" for s in selects)

    inputs = _find_components(root, dmc.NumberInput)
    assert all(i.id["type"] == "settings-param" for i in inputs)
    rotation = next(i for i in inputs
                    if i.id["stage"] == "orientation"
                    and i.id["param"] == "rotation_degrees")
    assert rotation.value == 90
    # box params render one input per box element (crop_box and page_box)
    crop_inputs = [i for i in inputs if i.id["stage"] == "crop"]
    assert len([i for i in crop_inputs
                if i.id["param"].startswith("crop_box:")]) == 4
    assert len([i for i in crop_inputs
                if i.id["param"].startswith("page_box:")]) == 4
