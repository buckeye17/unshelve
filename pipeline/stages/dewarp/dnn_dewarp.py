"""Perspective/dewarp correction (stub — returns identity until DL model integrated).

MODEL_ID documents the intended HuggingFace model for future integration.
"""
from __future__ import annotations
import numpy as np

from pipeline.stages.tool_spec import ToolSpec, ToolResult

MODEL_ID = "nielsr/deformable-detr-detic"  # placeholder — not yet loaded
_model = None

PARAMETER_SCHEMA: list[dict] = []


def compute(image: np.ndarray, params: dict) -> ToolResult:
    h, w = image.shape[:2]
    return ToolResult(
        stage="dewarp",
        tool_name="dnn_dewarp",
        params={
            "corners": [[0, 0], [w, 0], [w, h], [0, h]],
            "target_aspect_ratio": w / h,
        },
        confidence=None,
        warnings=["DNN dewarp model not loaded; returning identity transform."],
    )


def apply(image: np.ndarray, result: ToolResult) -> np.ndarray:
    # With identity corners no warp is needed
    import cv2
    corners = result["params"].get("corners")
    if corners is None:
        return image
    h, w = image.shape[:2]
    src = np.float32(corners)
    # Check if corners are basically the image boundary
    identity_src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if np.allclose(src, identity_src, atol=5):
        return image
    aspect = result["params"].get("target_aspect_ratio", w / h)
    dst_h = max(h, w)
    dst_w = int(dst_h * aspect)
    dst = np.float32([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (dst_w, dst_h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)


TOOL: ToolSpec = {
    "stage": "dewarp",
    "name": "dnn_dewarp",
    "display_name": "DNN Dewarp (identity stub)",
    "parameter_schema": PARAMETER_SCHEMA,
    # Corner handles need an on-canvas editor; no simple control fits, so the
    # stub exposes no adjustable computed values.
    "result_schema": [],
    "compute": compute,
    "apply": apply,
}
