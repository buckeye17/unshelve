"""Prove the CV Orientation (Projection Profile) tool works on a synthetic
text page.

The synthetic image mimics a scanned document: dark word-like blocks arranged
in horizontal text lines on a white page.  A projection-profile method scores
candidate rotations by row-sum variance, which is maximal when text lines are
horizontal — so it can tell portrait from landscape, but is inherently blind
to 180° flips (row sums are symmetric under a half turn).  The assertions
reflect exactly what the method can prove:

* an upright page is NOT rotated sideways (result is 0 or 180), and
* a sideways page (rotated 90 degrees either way) is detected and corrected so
  the text lines are horizontal again.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest


def make_text_page(width: int = 300, height: int = 400,
                   word_len: tuple[int, int] = (20, 50)) -> np.ndarray:
    """White portrait page with dark word-like blocks in horizontal lines."""
    rng = np.random.default_rng(42)
    page = np.full((height, width, 3), 245, dtype=np.uint8)
    y = 40
    while y < height - 40:
        x = 30
        while x < width - 60:
            length = int(rng.integers(*word_len))
            page[y:y + 8, x:min(x + length, width - 30)] = 20
            x += length + 10
        y += 24
    return page


def line_axis_variances(image: np.ndarray) -> tuple[float, float]:
    """(row-sum variance, column-sum variance) of the binarised image.
    Horizontal text lines → row variance ≫ column variance."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return float(np.var(binary.sum(axis=1))), float(np.var(binary.sum(axis=0)))


def test_synthetic_page_has_horizontal_text_lines():
    """Sanity-check the fixture itself: lines are dominantly horizontal."""
    page = make_text_page()
    rows_var, cols_var = line_axis_variances(page)
    assert rows_var > cols_var * 3


def test_upright_page_is_not_rotated_sideways():
    from pipeline.stages.orientation.cv_orientation_tool import compute

    result = compute(make_text_page(), {})
    rotation = result["params"]["rotation_degrees"]
    # 0 and 180 are indistinguishable to a projection profile; what matters
    # is that an upright page is never turned sideways.
    assert rotation in (0, 180)
    assert result["confidence"] is not None
    assert 0.0 <= result["confidence"] <= 1.0


def test_small_skew_does_not_fool_orientation_detection():
    """The orientation tool only decides quarter turns (fine angles are the
    deskew stage's job, see test_deskew.py) — but a realistic page carrying a
    few degrees of scanner skew must still land on the right quarter turn."""
    import cv2
    from pipeline.stages.orientation.cv_orientation_tool import compute

    page = make_text_page()
    h, w = page.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0)  # 3° skew
    skewed = cv2.warpAffine(page, M, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(245, 245, 245))

    assert compute(skewed, {})["params"]["rotation_degrees"] in (0, 180)
    sideways_skewed = np.rot90(skewed, k=1)
    assert compute(sideways_skewed, {})["params"]["rotation_degrees"] in (90, 270)


@pytest.mark.parametrize("quarter_turns", [1, 3],
                         ids=["rotated-90-ccw", "rotated-90-cw"])
def test_sideways_page_is_detected_and_corrected(quarter_turns):
    from pipeline.stages.orientation.cv_orientation_tool import compute, apply

    page = make_text_page()                      # 400x300 portrait
    sideways = np.rot90(page, k=quarter_turns)   # 300x400 landscape

    result = compute(sideways, {})
    rotation = result["params"]["rotation_degrees"]
    assert rotation in (90, 270), \
        f"sideways page not detected (rotation_degrees={rotation})"

    corrected = apply(sideways, result)
    # Back to portrait...
    assert corrected.shape[:2] == page.shape[:2]
    # ...and pixel-identical to the upright page, up to the 180° flip a
    # projection profile cannot detect.  (Quarter turns use the lossless
    # np.rot90 path, so exact equality is expected.)
    upright = np.array_equal(corrected, page)
    flipped = np.array_equal(corrected, np.rot90(page, k=2))
    assert upright or flipped, \
        "correction did not restore the page to upright (or its 180° flip)"
