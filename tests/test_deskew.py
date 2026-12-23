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
