"""reapply_page_with_override: manual adjustment of one stage's computed value
replays earlier stages, recomputes later ones, and preserves other manual
overrides."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _find_components(node, cls):
    """Collect all components of *cls* in a Dash component tree."""
    found, stack = [], [node]
    while stack:
        n = stack.pop()
        if isinstance(n, cls):
            found.append(n)
        children = getattr(n, "children", None)
        if isinstance(children, (list, tuple)):
            stack.extend(children)
        elif children is not None:
            stack.append(children)
    return found


@pytest.fixture
def processed_page(tmp_path: Path):
    """One synthetic page run through the default pipeline; returns
    (input_dir, filename, stage_configs, transforms in store format)."""
    from config import DEFAULT_STAGE_CONFIGS
    from pipeline.runner import process_page
    from store.cache import load_image

    rng = np.random.default_rng(0)
    canvas = np.full((400, 300, 3), 40, dtype=np.uint8)
    page = rng.normal(225, 8, (300, 200, 3)).clip(0, 255).astype(np.uint8)
    page[60:65, 30:170] = 30
    page[100:105, 30:170] = 30
    canvas[50:350, 50:250] = page
    filename = "scan_000.png"
    Image.fromarray(canvas).save(tmp_path / filename)

    stage_configs = [dict(c) for c in DEFAULT_STAGE_CONFIGS]
    raw = load_image(tmp_path / filename)
    results = process_page(
        raw, stage_configs,
        file_path=str(tmp_path / filename),
        cache_dir=tmp_path / ".unshelve",
        filename=filename,
    )
    transforms = {
        stage: {
            "tool": r["tool_name"],
            "params": r["params"],
            "confidence": r["confidence"],
            "manual_override": False,
        }
        for stage, r in results.items()
    }
    return tmp_path, filename, stage_configs, transforms


def test_override_rotation_marks_manual_and_recomputes_downstream(processed_page):
    from pipeline.runner import reapply_page_with_override
    from store.cache import ImageCache

    input_dir, filename, stage_configs, transforms = processed_page
    cache = ImageCache(input_dir / ".unshelve")

    # Pretend the user had already manually tuned the enhance stage
    transforms["enhance"]["params"]["clip_limit"] = 5.0
    transforms["enhance"]["manual_override"] = True

    proc_mtime = cache.processed_path(filename).stat().st_mtime_ns
    thumb_mtime = cache.thumb_path(filename).stat().st_mtime_ns

    # -90 exercises the signed slider range; apply() takes degrees % 360
    new = reapply_page_with_override(
        input_dir, filename, stage_configs, transforms,
        "orientation", {"rotation_degrees": -90},
    )

    # Override applied and flagged
    assert new["orientation"]["params"]["rotation_degrees"] == -90
    assert new["orientation"]["manual_override"] is True

    # The orientation stage output really is rotated (400x300 -> 300x400)
    rotated = cache.load_image(cache.stage_path(filename, "orientation"))
    assert rotated.shape[:2] == (300, 400)

    # Downstream stages were recomputed automatically...
    assert new["deskew"]["manual_override"] is False
    assert new["crop"]["manual_override"] is False
    # ...except the one the user had manually overridden, which is replayed
    assert new["enhance"]["manual_override"] is True
    assert new["enhance"]["params"]["clip_limit"] == 5.0

    # Processed image and thumbnail were refreshed
    assert cache.processed_path(filename).stat().st_mtime_ns > proc_mtime
    assert cache.thumb_path(filename).stat().st_mtime_ns > thumb_mtime


def test_override_later_stage_replays_earlier_stages_unchanged(processed_page):
    from pipeline.runner import reapply_page_with_override

    input_dir, filename, stage_configs, transforms = processed_page
    original_crop = dict(transforms["crop"]["params"])

    new = reapply_page_with_override(
        input_dir, filename, stage_configs, transforms,
        "enhance", {"clip_limit": 7.0},
    )

    assert new["enhance"]["params"]["clip_limit"] == 7.0
    assert new["enhance"]["manual_override"] is True

    # Stages before the override replay their stored values exactly
    assert new["crop"]["params"] == original_crop
    assert new["crop"]["manual_override"] is False
    assert new["deskew"]["params"] == transforms["deskew"]["params"]


def test_no_run_buttons_in_accordion():
    """Both per-stage run buttons are gone: the selected page re-runs
    automatically on tool/value changes, and project-wide defaults are
    applied from the Settings panel."""
    from dash import html
    from config import DEFAULT_STAGE_CONFIGS
    from components.pipeline_panel import make_stage_accordion

    sections = make_stage_accordion(
        [dict(c) for c in DEFAULT_STAGE_CONFIGS],
        {c["stage"]: [{"value": c["tool_name"], "label": c["tool_name"]}]
         for c in DEFAULT_STAGE_CONFIGS},
    )
    buttons = [b for section in sections
               for b in _find_components(section, html.Button)]
    types = {b.id["type"] for b in buttons if isinstance(b.id, dict)}
    assert "run-page-btn" not in types
    assert "run-all-btn" not in types


def test_mantine_dropdown_panels_render_black_text():
    """Mantine portal panels (Select dropdowns, menus, popovers) are light;
    a global stylesheet rule must stop them inheriting the app's cream body
    color, which made dropdown options barely visible."""
    css = (Path(__file__).parent.parent / "assets" / "app.css").read_text(encoding="utf-8")
    rule_start = css.find('[class*="mantine-"][class*="-dropdown"]')
    assert rule_start != -1, "global Mantine dropdown color rule missing"
    rule_block = css[rule_start:css.find("}", rule_start)]
    assert "color: #000" in rule_block


def test_reset_returns_stage_to_automatic_value(processed_page):
    """The reset path (override_params=None) recomputes the stage and clears
    its manual flag, while preserving other stages' manual overrides."""
    from pipeline.runner import reapply_page_with_override

    input_dir, filename, stage_configs, transforms = processed_page
    auto_rotation = transforms["orientation"]["params"]["rotation_degrees"]

    overridden = reapply_page_with_override(
        input_dir, filename, stage_configs, transforms,
        "orientation", {"rotation_degrees": -90},
    )
    assert overridden["orientation"]["manual_override"] is True

    reset = reapply_page_with_override(
        input_dir, filename, stage_configs, overridden,
        "orientation", None,
    )
    assert reset["orientation"]["manual_override"] is False
    assert reset["orientation"]["params"]["rotation_degrees"] == auto_rotation


def test_expansion_disables_below_and_collapse_restores():
    """Expanding a section disables every stage below it; collapsing (or
    switching sections) restores the enabled flags saved at expansion."""
    from config import DEFAULT_STAGE_CONFIGS
    from callbacks.pipeline_callbacks import _expansion_update

    configs = [dict(c) for c in DEFAULT_STAGE_CONFIGS]
    # defaults: dewarp (idx 2) and ocr (idx 8) are disabled

    # Expand Deskew (idx 1): stages 2-8 disabled, prior flags snapshotted
    state, updates = _expansion_update(1, {"expanded": None}, configs)
    assert state["expanded"] == 1
    assert updates == {2: False, 3: False, 4: False, 5: False, 6: False,
                       7: False, 8: False}
    assert state["saved_enabled"] == {
        "2": False, "3": True, "4": True, "5": True, "6": True,
        "7": True, "8": False}

    # Switch to Crop (idx 3): below-Deskew flags restored first, then 4-8
    # disabled with their *restored* values snapshotted
    state2, updates2 = _expansion_update(3, state, configs)
    assert state2["expanded"] == 3
    assert updates2[2] is False   # dewarp restored to its original (disabled)
    assert updates2 == {2: False, 3: True, 4: False, 5: False, 6: False,
                        7: False, 8: False}
    assert state2["saved_enabled"] == {"4": True, "5": True, "6": True,
                                       "7": True, "8": False}

    # Collapse Crop: stages 4-8 restored exactly as before it was expanded
    state3, updates3 = _expansion_update(3, state2, configs)
    assert state3 == {"expanded": None, "saved_enabled": {}}
    assert updates3 == {4: True, 5: True, 6: True, 7: True, 8: False}


def test_editor_preview_reflects_only_enabled_stages(processed_page):
    """With trailing stages disabled (accordion expansion), the processed
    preview shows the output of the last *enabled* stage, not the final
    pipeline result."""
    from store.cache import ImageCache, path_to_b64
    from callbacks.editor_callbacks import (_effective_processed_path,
                                            _get_image_src)

    input_dir, filename, stage_configs, _ = processed_page
    cache = ImageCache(input_dir / ".unshelve")
    page = {"filename": filename, "is_blank": False}

    # All stages enabled → last enabled is binarize → same as final processed
    project = {"input_dir": str(input_dir), "stage_configs": stage_configs,
               "pages": [page]}
    assert _effective_processed_path(project, cache, filename) == \
        cache.stage_path(filename, "binarize")

    # Disable everything after deskew (what expanding Deskew does)
    configs = [dict(c) for c in stage_configs]
    for c in configs:
        if c["stage"] in ("dewarp", "crop", "enhance", "margin", "scale",
                          "binarize", "ocr"):
            c["enabled"] = False
    project["stage_configs"] = configs

    path = _effective_processed_path(project, cache, filename)
    assert path == cache.stage_path(filename, "deskew")
    assert _get_image_src(project, page, "processed") == path_to_b64(path)

    # No image stages enabled at all → raw fallback
    for c in configs:
        c["enabled"] = False
    src = _get_image_src(project, page, "processed")
    assert src is not None  # falls back to the raw image
    assert src != path_to_b64(cache.processed_path(filename))


def test_reopen_without_project_file_hydrates_transforms(processed_page):
    """Opening a directory whose pages were processed (but whose project file
    was never saved) restores transforms — including manual overrides — from
    the per-page cache, so the pipeline panel shows the computed values."""
    from dash import no_update
    from pipeline.runner import reapply_page_with_override
    from callbacks.project_callbacks import cb_load_project

    input_dir, filename, stage_configs, transforms = processed_page
    reapply_page_with_override(
        input_dir, filename, stage_configs, transforms,
        "orientation", {"rotation_degrees": -90},
    )

    out = cb_load_project(1, str(input_dir))
    page = out[0]["pages"][0]
    restored = page["transforms"]

    assert restored["orientation"]["params"]["rotation_degrees"] == -90
    assert restored["orientation"]["manual_override"] is True
    assert restored["deskew"]["params"], "auto stage transforms not hydrated"
    assert "ocr" not in restored
    assert out[6] is no_update, "already-processed pages must not resubmit"


def test_rotation_slider_range_and_legacy_value_wrapping():
    """The rotation slider spans [-180, 180]; values stored before the signed
    range (e.g. EXIF 270) fold into it for display and compare as equal."""
    from pipeline.stages.orientation.exif_tool import RESULT_SCHEMA
    from components.pipeline_panel import _build_result_control
    from callbacks.pipeline_callbacks import _values_equal

    spec = RESULT_SCHEMA[0]
    assert (spec["min"], spec["max"]) == (-180, 180)

    # Legacy 270° renders as -90 on the signed slider and its typed input
    import dash_mantine_components as dmc
    control = _build_result_control("orientation", spec, {"rotation_degrees": 270})
    [slider] = _find_components(control, dmc.Slider)
    assert slider.value == -90
    [typed_input] = _find_components(control, dmc.NumberInput)
    assert typed_input.value == -90

    # Wrap-aware comparison: re-render echoes must not look like user edits
    assert _values_equal(270, -90, wrap=360)
    assert _values_equal(-180, 180, wrap=360)
    assert not _values_equal(90, 180, wrap=360)
    assert not _values_equal(90, 180)


def test_every_slider_control_has_a_typed_input():
    """Each slider-adjustable computed value also offers a numeric input
    (with stepper arrows) so the user can type the exact value or nudge it
    by one step, and both controls target the same param.  The slider must
    not pop a value label on hover — the input shows the value instead."""
    import dash_mantine_components as dmc
    from pipeline.registry import REGISTRY
    from components.pipeline_panel import _build_result_control

    for stage, tools in REGISTRY.items():
        for tool in tools:
            for spec in tool.get("result_schema", []):
                control = _build_result_control(stage, spec, {}, manual=True)
                where = f"{stage}/{tool['name']}/{spec['name']}"

                # Every adjustable control has a reset-to-auto button
                resets = _find_components(control, dmc.ActionIcon)
                assert len(resets) == 1, f"{where} lacks a reset button"
                assert resets[0].id["type"] == "result-param-reset"
                assert resets[0].disabled is False  # active when manual

                if spec["type"] != "slider":
                    continue
                [slider] = _find_components(control, dmc.Slider)
                inputs = _find_components(control, dmc.NumberInput)
                assert len(inputs) == 1, f"{where} lacks a typed input"
                assert slider.id["param"] == inputs[0].id["param"]
                assert slider.id["control"] != inputs[0].id["control"]
                # Stepper arrows shown; nudge by exactly one slider increment
                assert getattr(inputs[0], "hideControls", None) is False
                assert getattr(inputs[0], "step", None) == spec.get("step")
                # No value bubble on the slider handle
                assert getattr(slider, "showLabelOnHover", None) is False

                # Reset is disabled while the stage value is automatic
                auto_control = _build_result_control(stage, spec, {}, manual=False)
                [auto_reset] = _find_components(auto_control, dmc.ActionIcon)
                assert auto_reset.disabled is True


def test_rotation_adjustable_in_tenth_degree_increments():
    """The orientation slider covers [-180, 180] in 0.1° steps with the
    handle centred (default 0), and apply() handles fractional angles."""
    import numpy as np
    from pipeline.stages.orientation.exif_tool import RESULT_SCHEMA, apply

    spec = RESULT_SCHEMA[0]
    assert spec["step"] == 0.1
    assert (spec["min"], spec["max"]) == (-180, 180)
    assert spec["default"] == 0  # symmetric range → handle sits in the middle

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    # 45° expands the canvas to ~100·(cos45 + sin45) ≈ 141 px
    rot45 = apply(image, {"params": {"rotation_degrees": 45}})
    assert abs(rot45.shape[0] - 141) <= 1 and abs(rot45.shape[1] - 141) <= 1

    # A fractional angle is honoured: 2.5° expands the canvas to
    # 100·(cos2.5 + sin2.5) ≈ 104 px
    rot25 = apply(image, {"params": {"rotation_degrees": 2.5}})
    assert rot25.shape[0] == rot25.shape[1]
    assert abs(rot25.shape[0] - 104) <= 1

    # Exact quarter turns keep the lossless fast path (no interpolation)
    rot90 = apply(image, {"params": {"rotation_degrees": 90.0}})
    assert np.array_equal(rot90, np.rot90(image, k=3))


def test_rotation_apply_handles_negative_degrees():
    """apply() rotates -90 and 270 identically (degrees % 360)."""
    import numpy as np
    from pipeline.stages.orientation.exif_tool import apply

    image = np.zeros((4, 2, 3), dtype=np.uint8)
    image[0, 0] = 255  # mark one corner

    neg = apply(image, {"params": {"rotation_degrees": -90}})
    pos = apply(image, {"params": {"rotation_degrees": 270}})
    assert neg.shape == pos.shape == (2, 4, 3)
    assert np.array_equal(neg, pos)
