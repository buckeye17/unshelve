"""How a book is processed: for each step whether it is on, its tool and the
tool's settings, and who chose that and why.

Every page goes through the same recipe, so a setting is worth having here only
if one value is right for a whole book: how much grey a page of text may have,
how far around a stroke its paper is judged by. What is right for a single
page, such as a crop box, is computed page by page or set on that page.

The recipe is kept in the project's stage_configs (store.project.StageConfig).
Tools and settings that can be chosen for a book say in "about" what they are
good for.
"""
from __future__ import annotations

from config import DEFAULT_STAGE_CONFIGS, STAGE_DISPLAY_NAMES
from pipeline.registry import REGISTRY, get_tool

_STANDARD = {cfg["stage"]: cfg for cfg in DEFAULT_STAGE_CONFIGS}


class NotForBooks(Exception):
    """This can't be chosen for a whole book. The text is for the agent."""


# ── What there is to choose ───────────────────────────────────────────────────

def tools_for(stage: str) -> list[dict]:
    """The tools that can work on a whole book, the standard one first."""
    return sorted((tool for tool in REGISTRY.get(stage, []) if "about" in tool),
                  key=lambda tool: tool["name"] != standard_tool(stage))


def settings_for(tool: dict) -> list[dict]:
    """The settings worth choosing for a book (entries of parameter_schema)."""
    return [spec for spec in tool["parameter_schema"] if "about" in spec]


def standard_tool(stage: str) -> str:
    return _STANDARD[stage]["tool_name"]


def check(stage: str, tool_name: str, settings: dict) -> None:
    """Raises NotForBooks. None as a value stands for the tool's own."""
    tools = {tool["name"]: tool for tool in tools_for(stage)}
    if tool_name not in tools:
        raise NotForBooks(
            f"The step {stage} has no tool {tool_name} for a whole book. There "
            f"are: {', '.join(tools)}.")
    specs = {spec["name"]: spec for spec in settings_for(tools[tool_name])}
    for name, value in settings.items():
        if name not in specs:
            raise NotForBooks(f"The settings of {stage} ({tool_name}) are: "
                              f"{', '.join(specs) or 'none'}.")
        if value is not None and not _fits(specs[name], value):
            raise NotForBooks(f"{name} takes {values(specs[name])}.")


def _fits(spec: dict, value) -> bool:
    if spec["type"] == "checkbox":
        return isinstance(value, bool)
    if spec["type"] == "select":
        return value in spec["options"]
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and spec["min"] <= value <= spec["max"]


def values(spec: dict) -> str:
    """What a setting can be, in words."""
    if spec["type"] == "checkbox":
        return "true or false"
    if spec["type"] == "select":
        return f"one of {', '.join(spec['options'])}"
    return f"a number from {spec['min']} to {spec['max']}"


# ── What is chosen ────────────────────────────────────────────────────────────

def settings_of(cfg: dict) -> dict:
    """The settings of the book's tool that were chosen, without what
    processing keeps in the same place."""
    return {name: value for name, value in (cfg.get("params") or {}).items()
            if name != "book_design"}


def is_standard(cfg: dict) -> bool:
    """Whether the step works as it does on any book. Text recognition may be
    on or off."""
    standard = _STANDARD[cfg["stage"]]
    return cfg["tool_name"] == standard["tool_name"] \
        and not settings_of(cfg) and not cfg.get("manual_params") \
        and (cfg["stage"] == "ocr"
             or cfg.get("enabled", True) == standard["enabled"])


def is_users(cfg: dict) -> bool:
    """Whether the step is as the user wants it. A book from before the
    choices were recorded doesn't say who changed a step: the user, then.
    Turning the text recognition on or off chooses nothing about how it is
    done."""
    choice = cfg.get("choice")
    if cfg["stage"] == "ocr" and is_standard(cfg):
        return False
    return choice["by_user"] if choice else not is_standard(cfg)


def signature(project: dict) -> list:
    """Changes when pages or their text come out differently: the steps
    without their reasons. Whether the text is read makes no difference."""
    return [[cfg["stage"], cfg["tool_name"],
             cfg["stage"] == "ocr" or cfg.get("enabled", True),
             settings_of(cfg), cfg.get("manual_params") or {}]
            for cfg in project["stage_configs"]]


def describe(project: dict) -> list[dict]:
    """The recipe for people to read, one entry per step, in order:

    stage, name (of the step), on, tool (its name for people), tool_name,
    standard (nothing differs from any other book), settings and by_hand (each
    {name, label, value}; by_hand are values the user has fixed on every page,
    in place of what the tool finds), and choice (by, by_user, at and why, or
    None where nobody has chosen anything)."""
    found = []
    for cfg in project["stage_configs"]:
        tool = get_tool(cfg["stage"], cfg["tool_name"])
        found.append({
            "stage": cfg["stage"], "name": STAGE_DISPLAY_NAMES[cfg["stage"]],
            "on": cfg.get("enabled", True), "tool": tool["display_name"],
            "tool_name": cfg["tool_name"], "standard": is_standard(cfg),
            "settings": _labelled(tool["parameter_schema"], settings_of(cfg)),
            "by_hand": _labelled(tool.get("result_schema", []),
                                 cfg.get("manual_params") or {}),
            "choice": cfg.get("choice")})
    return found


def _labelled(specs: list[dict], values: dict) -> list[dict]:
    labels = {spec["name"]: spec["label"] for spec in specs}
    return [{"name": name, "label": labels.get(name, name), "value": value}
            for name, value in values.items()]
