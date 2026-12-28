"""Prove the deskew tools detect small angular deviations on a synthetic
text page.

Quarter-turn orientation is the orientation stage's job (test_cv_orientation);
this covers the complementary claim: a page skewed by a few degrees — the
typical imprecise-scanner-placement case — is measured to sub-degree accuracy
and corrected so the text lines are horizontal again.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from tests.test_cv_orientation import make_text_page, line_axis_variances


def make_skewed_page(angle_degrees: float) -> np.ndarray:
    """Text page with long lines, rotated by *angle_degrees* (cv2 convention:
    positive = counter-clockwise) on an expanded white canvas."""
    page = make_text_page(width=500, height=400, word_len=(80, 160))
    h, w = page.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_degrees, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(page, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(245, 245, 245))


TOOLS = ["hough_deskew", "projection_profile_deskew", "dl_deskew"]
ANGLES = [3.7, -2.4, 1.1]


@pytest.mark.parametrize("tool_name", TOOLS)
@pytest.mark.parametrize("angle", ANGLES)
def test_small_skew_is_measured_and_corrected(tool_name, angle):
    from pipeline.registry import get_tool

    tool = get_tool("deskew", tool_name)
    skewed = make_skewed_page(angle)

    # Short word edges need a lower line-length floor for the Hough variants;
    # this is one of the tool's exposed tuning params, not a test hack.
    params = {"min_line_length_ratio": 10} if "hough" in tool_name or tool_name == "dl_deskew" else {}
    result = tool["compute"](skewed, params)
    detected = result["params"]["skew_angle_degrees"]

    # The measured magnitude matches the injected skew to sub-degree accuracy
    assert abs(abs(detected) - abs(angle)) < 0.6, \
        f"{tool_name}: injected {angle}°, detected {detected}°"

    # Applying the result actually levels the text lines.  (This also pins
    # the sign convention: a wrong sign would double the skew, not remove it.)
    corrected = tool["apply"](skewed, result)
    rows_var, cols_var = line_axis_variances(corrected)
    assert rows_var > cols_var * 3, \
        f"{tool_name}: correction left the text lines skewed"


@pytest.mark.parametrize("tool_name", TOOLS)
def test_straight_page_measures_near_zero_skew(tool_name):
    from pipeline.registry import get_tool

    tool = get_tool("deskew", tool_name)
    straight = make_text_page(width=500, height=400, word_len=(80, 160))
    params = {"min_line_length_ratio": 10} if "hough" in tool_name or tool_name == "dl_deskew" else {}
    detected = tool["compute"](straight, params)["params"]["skew_angle_degrees"]
    assert abs(detected) < 0.5, f"{tool_name}: phantom skew {detected}° on a straight page"


def _lines(columns, fan: float = 0.0) -> np.ndarray:
    """A page of printed lines, *fan* degrees steeper at the bottom than at
    the top."""
    page = np.full((1400, 1000, 3), 235, np.uint8)
    for y in range(150, 1250, 30):
        slope = np.tan(np.radians(fan * (y - 700) / 1100))
        for x in range(150, 850, 14):
            if (x // 14) % 7 and columns(x):
                top = round(y + slope * (x - 500))
                page[top:top + 14, x:x + 8] = 25
    return page


@pytest.mark.parametrize("angle", [0.3, 0.5, -0.65, 1.45, -2.4])
def test_the_angle_is_finer_than_whole_degrees(angle):
    """The Hough transform's own steps left most pages up to half a degree
    from level."""
    from pipeline.registry import get_tool
    from pipeline.stages.deskew import rotate_expanded

    tool = get_tool("deskew", "hough_deskew")
    tilted = rotate_expanded(_lines(lambda x: True), angle)
    found = tool["compute"](tilted, {})["params"]["skew_angle_degrees"]
    assert abs(found + angle) <= 0.1


def test_an_index_in_columns_is_not_tilted():
    """Kept for Jesus 200: one degree of tilt put on a straight page of
    numbers in columns."""
    from pipeline.stages.deskew import refine_angle
    page = _lines(lambda x: x // 100 % 2)
    assert abs(refine_angle(page, 1.0)) <= 0.1


def test_lines_that_fan_out_are_level_in_the_middle():
    from pipeline.stages.deskew import refine_angle
    assert abs(refine_angle(_lines(lambda x: True, fan=1.2), 0.0)) <= 0.15


def test_two_halves_at_different_angles_share_the_tilt():
    """The Book of Why 261: text above and below a diagram, almost a degree
    apart. Neither half may set the angle alone."""
    from pipeline.stages.deskew import refine_angle, rotate_expanded
    page = _lines(lambda x: True)
    page[700:] = rotate_expanded(page, -0.8)[700:1400, :1000]
    assert abs(refine_angle(page, 0.0) - 0.4) <= 0.15


def test_a_page_without_lines_keeps_the_first_estimate():
    from pipeline.stages.deskew import refine_angle
    specks = np.full((1400, 1000, 3), 235, np.uint8)
    rng = np.random.default_rng(1)
    for x, y in zip(rng.integers(20, 970, 900), rng.integers(20, 1370, 900)):
        specks[y:y + 9, x:x + 9] = 25
    assert refine_angle(specks, 0.7) == 0.7
    assert refine_angle(np.full_like(specks, 235), 0.7) == 0.7


@pytest.mark.parametrize("tool_name", TOOLS)
def test_white_rim_of_a_scan_does_not_hide_the_scanner_bed(tool_name):
    """Liberating Romans 205, 229 and 231: the scan's last rows are pure
    white. Repeated into the corners, they put a white strip between the bed
    and the edge, where the crop looks for it."""
    from pipeline.registry import get_tool

    scan = np.full((1400, 1000, 3), 235, np.uint8)
    for y in range(200, 1200, 30):
        for x in range(200, 800, 14):
            if (x // 14) % 7:
                scan[y:y + 14, x:x + 8] = 25
    scan[1370:] = 15                             # scanner bed
    scan[1398:] = 255                            # the white rim
    out = get_tool("deskew", tool_name)["apply"](
        scan, {"params": {"skew_angle_degrees": 1.5}})
    assert (out[-1] < 40).mean() > 0.9, "white strip along the bottom"

    crop = get_tool("crop", "tight_text_crop")
    result = crop["compute"](out, {})
    assert result["params"]["crop_box"][3] < 1260, "bed is still in the crop"


def test_a_page_that_is_straight_is_returned_unchanged():
    from pipeline.stages.deskew import rotate_expanded
    page = make_text_page()
    assert rotate_expanded(page, 0.02) is page
