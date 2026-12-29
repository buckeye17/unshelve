"""Values that are set for the whole book."""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PIL import Image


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
