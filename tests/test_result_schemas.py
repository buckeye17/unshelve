"""Every image-transform tool exposes a result_schema whose entries match the
params its compute() actually emits, so the pipeline panel can render a
control for each automatically chosen value."""
from __future__ import annotations

import numpy as np


def test_result_schemas_match_computed_params():
    from pipeline.registry import REGISTRY

    image = np.full((60, 40, 3), 200, dtype=np.uint8)
    image[20:25, 5:35] = 30  # a dark line so detectors have something to find

    for stage, tools in REGISTRY.items():
        if stage == "ocr":
            continue
        for tool in tools:
            schema = tool.get("result_schema")
            assert schema is not None, \
                f"{stage}/{tool['name']} has no result_schema"

            for spec in schema:
                assert {"name", "type", "label"} <= spec.keys(), \
                    f"{stage}/{tool['name']} schema entry incomplete: {spec}"
                if spec["type"] == "slider":
                    assert "min" in spec and "max" in spec
                if spec["type"] == "box":
                    assert spec.get("components"), \
                        f"{stage}/{tool['name']} box entry needs components"

            result = tool["compute"](image, {})
            for spec in schema:
                assert spec["name"] in result["params"], (
                    f"{stage}/{tool['name']}: schema names "
                    f"'{spec['name']}' but compute() emitted "
                    f"{sorted(result['params'])}"
                )
