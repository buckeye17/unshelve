"""Tool registry — auto-discovers TOOL dicts from all stages/<stage>/*.py modules."""
from __future__ import annotations
import importlib
import pkgutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.stages.tool_spec import ToolSpec

# Stage directories relative to pipeline/stages/
_STAGES_PKG = "pipeline.stages"
_STAGE_DIRS = ["orientation", "deskew", "dewarp", "crop", "enhance", "margin",
               "scale", "binarize", "ocr"]

# Stage → list[ToolSpec]
REGISTRY: dict[str, list["ToolSpec"]] = {}


def _build_registry() -> dict[str, list["ToolSpec"]]:
    registry: dict[str, list] = {s: [] for s in _STAGE_DIRS}
    stages_path = Path(__file__).parent / "stages"

    for stage_name in _STAGE_DIRS:
        stage_dir = stages_path / stage_name
        if not stage_dir.is_dir():
            continue

        pkg_name = f"{_STAGES_PKG}.{stage_name}"
        for _, module_name, is_pkg in pkgutil.iter_modules([str(stage_dir)]):
            if is_pkg or module_name in ("__init__", "tool_spec"):
                continue
            full_module = f"{pkg_name}.{module_name}"
            try:
                mod = importlib.import_module(full_module)
            except Exception as exc:
                print(f"[Registry] Could not import {full_module}: {exc}", file=sys.stderr)
                continue

            tool = getattr(mod, "TOOL", None)
            if tool is None:
                continue

            # Validate required keys
            required = {"stage", "name", "display_name", "parameter_schema", "compute", "apply"}
            missing = required - tool.keys()
            if missing:
                raise ValueError(
                    f"Module {full_module} TOOL dict is missing keys: {missing}"
                )
            if tool["stage"] != stage_name:
                raise ValueError(
                    f"Module {full_module} declares stage={tool['stage']!r} "
                    f"but lives under stages/{stage_name}/."
                )
            registry[stage_name].append(tool)

    return registry


REGISTRY = _build_registry()


def get_tool(stage: str, tool_name: str) -> "ToolSpec":
    """Return the ToolSpec for (stage, tool_name), raising KeyError if absent."""
    for tool in REGISTRY.get(stage, []):
        if tool["name"] == tool_name:
            return tool
    raise KeyError(f"Tool '{tool_name}' not found for stage '{stage}'.")


def tool_names_for_stage(stage: str) -> list[str]:
    return [t["name"] for t in REGISTRY.get(stage, [])]


def display_names_for_stage(stage: str) -> list[dict]:
    """Return [{"value": name, "label": display_name}, ...] for UI selectors."""
    return [{"value": t["name"], "label": t["display_name"]} for t in REGISTRY.get(stage, [])]


def page_tool(cfg: dict, entry: dict | None) -> str:
    """The tool one page uses for a stage: its own when it has one (chosen by
    hand, or because it was recognised as a cover), else the book's (*cfg*)."""
    entry = entry or {}
    if entry.get("tool") and (entry.get("tool_override")
                              or entry["tool"] == "cover_crop"):
        return entry["tool"]
    return cfg["tool_name"]
