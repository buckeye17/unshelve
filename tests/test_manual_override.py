"""reapply_page_with_override: manual adjustment of one stage's computed value
replays earlier stages, recomputes later ones, and preserves other manual
overrides."""
from __future__ import annotations
import copy
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture(scope="module")
def _processed_once(tmp_path_factory):
    """The page behind processed_page, run through the pipeline once."""
    tmp_path = tmp_path_factory.mktemp("processed")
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


@pytest.fixture
def processed_page(_processed_once, tmp_path: Path):
    """One synthetic page run through the default pipeline; returns
    (input_dir, filename, stage_configs, transforms in store format).
    Every test gets its own copy to change."""
    source, filename, stage_configs, transforms = _processed_once
    input_dir = tmp_path / "book"
    shutil.copytree(source, input_dir)
    return (input_dir, filename, copy.deepcopy(stage_configs),
            copy.deepcopy(transforms))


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


def _batch(input_dir, filename, stage_configs, transforms):
    """Process one page the way "Apply all" does; returns store format."""
    from pipeline.runner import _worker
    from store.project import page_overrides, store_transforms
    out = _worker((0, str(input_dir / filename), filename, stage_configs,
                   str(input_dir / ".unshelve"), None,
                   page_overrides(transforms)))
    return store_transforms(out["transforms"])


def _final(input_dir, filename):
    from store.cache import ImageCache
    cache = ImageCache(input_dir / ".unshelve")
    return cache.load_image(cache.processed_path(filename))


def test_manual_crop_starts_from_the_current_box_and_survives(processed_page):
    """Manual Crop on one page: starts from the box the page has, gets every
    later stage, survives "Apply all", save and reopen, and Reset page
    returns to the automatic result."""
    from pipeline.runner import reapply_page_with_override, reset_page
    from store.book import open_book

    input_dir, filename, configs, auto = processed_page
    book_tools = [c["tool_name"] for c in configs]
    auto_image = _final(input_dir, filename)

    box = auto["crop"]["params"]["crop_box"]
    chosen = reapply_page_with_override(
        input_dir, filename, configs, auto, "crop", {"crop_box": box},
        tool_name="manual_crop")
    assert chosen["crop"]["tool"] == "manual_crop"
    assert chosen["crop"]["params"]["crop_box"] == box

    box = [box[0] + 10, box[1], box[2] - 20, box[3]]
    edited = reapply_page_with_override(
        input_dir, filename, configs, chosen, "crop", {"crop_box": box})
    on = {c["stage"] for c in configs if c["enabled"]}
    assert set(edited) == on, "later stages were skipped"
    assert [c["tool_name"] for c in configs] == book_tools
    edited_image = _final(input_dir, filename)

    again = _batch(input_dir, filename, configs, edited)
    assert again["crop"] == edited["crop"]
    assert np.array_equal(_final(input_dir, filename), edited_image)

    open_book(input_dir)
    reopened = open_book(input_dir)["pages"][0]["transforms"]
    assert reopened["crop"] == edited["crop"]

    reset = reset_page(input_dir, filename, configs)
    assert reset["crop"]["tool"] == auto["crop"]["tool"]
    assert not any(e["manual_override"] or e["tool_override"]
                   for e in reset.values())
    assert np.array_equal(_final(input_dir, filename), auto_image)


def test_a_stage_image_is_made_again_when_a_batch_run_dropped_it(processed_page):
    from pipeline.runner import ensure_stage_image
    from store.cache import ImageCache
    input_dir, filename, configs, transforms = processed_page
    cache = ImageCache(input_dir / ".unshelve")
    crop = cache.stage_path(filename, "crop")
    expected = cache.load_image(crop)
    crop.unlink()
    assert ensure_stage_image(input_dir, filename, configs, transforms,
                              "crop") == crop
    assert np.array_equal(cache.load_image(crop), expected)


def test_page_choice_waits_while_its_stage_is_off(processed_page):
    from pipeline.runner import reapply_page_with_override

    input_dir, filename, configs, auto = processed_page
    edited = reapply_page_with_override(
        input_dir, filename, configs, auto, "deskew",
        {"skew_angle_degrees": 1.5})
    off = [{**c, "enabled": c["enabled"] and c["stage"] != "deskew"}
           for c in configs]
    without = _batch(input_dir, filename, off, edited)
    assert without["deskew"]["enabled"] is False
    assert without["deskew"]["params"]["skew_angle_degrees"] == 1.5
    back = _batch(input_dir, filename, configs, without)
    assert back["deskew"] == edited["deskew"]


def test_settings_value_is_not_a_page_choice(processed_page):
    """A book-wide manual value from Settings marks pages as manual, but
    clearing it must return them to automatic on the next run."""
    input_dir, filename, configs, auto = processed_page
    fixed = [{**c, "manual_params": {"skew_angle_degrees": 2.0}}
             if c["stage"] == "deskew" else c for c in configs]
    with_value = _batch(input_dir, filename, fixed, auto)
    assert with_value["deskew"]["params"]["skew_angle_degrees"] == 2.0
    assert with_value["deskew"]["from_settings"] is True
    cleared = _batch(input_dir, filename, configs, with_value)
    assert cleared["deskew"]["manual_override"] is False
    assert cleared["deskew"]["params"] == auto["deskew"]["params"]


def test_batch_run_drops_outdated_stage_images(processed_page):
    from store.cache import ImageCache
    input_dir, filename, configs, auto = processed_page
    cache = ImageCache(input_dir / ".unshelve")
    assert cache.stage_path(filename, "deskew").exists()
    _batch(input_dir, filename, configs, auto)
    assert not cache.stage_path(filename, "deskew").exists()
    assert cache.stage_path(filename, "crop").exists()


def test_reopen_without_project_file_hydrates_transforms(processed_page):
    """Opening a directory whose pages were processed (but whose project file
    was never saved) restores transforms — including manual overrides — from
    the per-page cache, so the pipeline panel shows the computed values."""
    from pipeline.runner import reapply_page_with_override
    from store.book import open_book, unprocessed_pages

    input_dir, filename, stage_configs, transforms = processed_page
    reapply_page_with_override(
        input_dir, filename, stage_configs, transforms,
        "orientation", {"rotation_degrees": -90},
    )

    project = open_book(input_dir)
    restored = project["pages"][0]["transforms"]

    assert restored["orientation"]["params"]["rotation_degrees"] == -90
    assert restored["orientation"]["manual_override"] is True
    assert restored["deskew"]["params"], "auto stage transforms not hydrated"
    assert "ocr" not in restored
    assert not unprocessed_pages(project)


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
