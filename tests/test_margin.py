"""Margin stage: rebuild clean page margins around the tight text crop,
preserving the text block's placement on the detected physical page."""
from __future__ import annotations

import numpy as np


def _make_scan(w=800, h=1100, page=(100, 0, 700, 1100), text=(180, 300, 620, 500)):
    """Synthetic scan: dark background, bright paper, black text block.

    Defaults: paper clipped top/bottom by the scan (common for book scans),
    bounded left/right by dark background.
    """
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    L, T, R, B = page
    img[T:B, L:R] = 250
    l, t, r, b = text
    # Text lines (leave line gaps so it looks like text, not a filled slab)
    for y in range(t, b, 20):
        img[y:y + 12, l:r] = 10
    return img


def test_tight_text_crop_reports_page_box():
    from pipeline.stages.crop.tight_text_crop import compute

    img = _make_scan()
    result = compute(img, {})
    l, t, r, b = result["params"]["crop_box"]
    L, T, R, B = result["params"]["page_box"]

    assert abs(l - 180) <= 2 and abs(r - 620) <= 2
    # Paper sides bounded by dark background are found; clipped sides extend
    # to the scan border
    assert abs(L - 100) <= 4 and abs(R - 700) <= 4
    assert T == 0 and B == 1100
    assert result["params"]["image_size"] == [800, 1100]


def test_margin_preserves_vertical_position_and_centres_horizontally():
    from pipeline.stages.margin.reconstruct_margins import compute, apply

    img = _make_scan()
    from pipeline.stages.crop.tight_text_crop import compute as crop_compute
    from pipeline.stages.crop.tight_text_crop import apply as crop_apply
    crop_result = crop_compute(img, {})
    cropped = crop_apply(img, crop_result)

    result = compute(cropped, {"prior_transforms": {"crop": crop_result["params"]}})
    pad_l, pad_t, pad_r, pad_b = result["params"]["pad_px"]

    cb, pb = crop_result["params"]["crop_box"], crop_result["params"]["page_box"]
    gaps = [cb[0] - pb[0], cb[1] - pb[1], pb[2] - cb[2], pb[3] - cb[3]]
    # Vertical: original gaps preserved; horizontal: centred
    assert pad_t == gaps[1] and pad_b == gaps[3]
    assert abs(pad_l - pad_r) <= 1
    assert pad_l + pad_r == gaps[0] + gaps[2]

    out = apply(cropped, result)
    # Canvas is the size of the detected paper
    assert out.shape[1] == cropped.shape[1] + gaps[0] + gaps[2]
    assert out.shape[0] == cropped.shape[0] + gaps[1] + gaps[3]
    # Padding is paper-coloured (bright), not black
    assert out[:5, :5].mean() > 200


def test_margin_vertical_placement_modes():
    from pipeline.stages.margin.reconstruct_margins import compute

    img = np.full((400, 300, 3), 245, dtype=np.uint8)
    prior = {"crop": {"crop_box": [100, 500, 400, 900],
                      "page_box": [50, 100, 450, 1300],
                      "image_size": [500, 1400]}}
    extra_v = (500 - 100) + (1300 - 900)  # 800

    for mode, check in [
        ("top",    lambda t, b: t < b and t + b == extra_v),
        ("bottom", lambda t, b: b < t and t + b == extra_v),
        ("center", lambda t, b: t == b == extra_v // 2),
    ]:
        result = compute(img, {"prior_transforms": prior,
                               "vertical_placement": mode})
        _, pad_t, _, pad_b = result["params"]["pad_px"]
        assert check(pad_t, pad_b), (mode, pad_t, pad_b)


def test_margin_falls_back_without_crop_context():
    from pipeline.stages.margin.reconstruct_margins import compute

    img = np.full((400, 300, 3), 245, dtype=np.uint8)
    result = compute(img, {})
    pads = result["params"]["pad_px"]
    expected = round(0.12 * 300)
    assert pads == [expected] * 4
    assert result["confidence"] < 0.5
    assert any("fallback" in w.lower() for w in result["warnings"])


def test_old_projects_gain_missing_margin_stage():
    """Loading a project saved before the margin stage existed splices the
    stage in at its pipeline position."""
    from callbacks.project_callbacks import _merge_missing_stages
    from store.project import Project, StageConfig
    from config import DEFAULT_STAGE_CONFIGS

    old = [StageConfig(**c) for c in DEFAULT_STAGE_CONFIGS
           if c["stage"] != "margin"]
    project = Project(stage_configs=old)
    _merge_missing_stages(project)
    assert [c.stage for c in project.stage_configs] == \
        [c["stage"] for c in DEFAULT_STAGE_CONFIGS]


def test_margin_mirrors_gap_when_paper_clipped_on_one_side():
    from pipeline.stages.margin.reconstruct_margins import compute

    img = np.full((400, 300, 3), 245, dtype=np.uint8)
    # Paper touches the scan's top border (T == 0) → top gap is a lower
    # bound; the bottom gap (200) should be mirrored upward
    prior = {"crop": {"crop_box": [100, 20, 400, 420],
                      "page_box": [50, 0, 450, 620],
                      "image_size": [500, 700]}}
    result = compute(img, {"prior_transforms": prior})
    _, pad_t, _, pad_b = result["params"]["pad_px"]
    assert pad_b == 200
    assert pad_t == 200  # mirrored from bottom, not the measured 20
