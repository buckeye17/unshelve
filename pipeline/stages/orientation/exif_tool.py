"""Orientation detection via EXIF metadata.

compute() reads EXIF Orientation tag from params["file_path"] (injected by the
runner).  If the tag is absent or the file path is unknown, returns 0°.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

from pipeline.stages.orientation import rotate_image
from pipeline.stages.tool_spec import ToolSpec, ToolResult

PARAMETER_SCHEMA: list[dict] = []

# Computed transform values the user can inspect/override in the UI.
# "wrap" lets the UI fold stored values into range (e.g. 270 displays as -90);
# apply() takes degrees % 360, so any representation rotates identically.
RESULT_SCHEMA: list[dict] = [
    {
        "name": "rotation_degrees",
        "type": "slider",
        "label": "Rotation (°)",
        "min": -180, "max": 180, "step": 0.1, "default": 0,
        "wrap": 360,
        "marks": {-180: "-180°", -90: "-90°", 0: "0°", 90: "90°", 180: "180°"},
    },
]

# EXIF Orientation tag values → rotation degrees needed to make the image upright
_EXIF_ROTATION = {
    1: 0,    # Normal
    3: 180,  # Upside-down
    6: 270,  # 90° CW → rotate 270° CCW to fix
    8: 90,   # 90° CCW → rotate 90° CCW to fix
    2: 0,    # Mirrored (not handled)
    4: 180,  # Mirrored + 180° (not handled)
    5: 90,   # Mirrored + 90° (not handled)
    7: 270,  # Mirrored + 270° (not handled)
}


def compute(image: np.ndarray, params: dict) -> ToolResult:
    file_path: str | None = params.get("file_path")
    rotation = 0
    confidence = None
    warnings: list[str] = []

    if file_path:
        try:
            img = Image.open(file_path)
            exif_data = img.getexif()
            # Tag 274 is 'Orientation'
            orientation_tag = exif_data.get(274)
            if orientation_tag is not None:
                rotation = _EXIF_ROTATION.get(int(orientation_tag), 0)
                confidence = 1.0
            else:
                warnings.append("No EXIF Orientation tag found; assuming 0°.")
        except Exception as exc:
            warnings.append(f"EXIF read error: {exc}")
    else:
        warnings.append("file_path not provided; EXIF cannot be read.")

    return ToolResult(
        stage="orientation",
        tool_name="exif_tool",
        params={"rotation_degrees": rotation},
        confidence=confidence,
        warnings=warnings,
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    return rotate_image(image, result["params"].get("rotation_degrees", 0))


TOOL: ToolSpec = {
    "stage": "orientation",
    "name": "exif_tool",
    "display_name": "EXIF Orientation",
    "about": "Turns the scan the way the camera noted. The standard.",
    "parameter_schema": PARAMETER_SCHEMA,
    "result_schema": RESULT_SCHEMA,
    "compute": compute,
    "apply": apply,
}
