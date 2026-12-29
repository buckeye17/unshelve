"""How the user wants their files made, and books worked on. Kept in the
user's own unshelve folder with the other settings; the web app changes them,
and whoever makes files or adds books starts from them."""
from __future__ import annotations

from agent import costs

# What the user can set for each kind of file, with the usual value. A book's
# own title and the place of the file are not among them
FILES = {
    "pdf": {
        "page_size": "Detected", "custom_width_mm": 210.0,
        "custom_height_mm": 297.0,
        "margin_top": 0.0, "margin_bottom": 0.0, "margin_left": 0.0,
        "margin_right": 0.0, "colour_mode": "Colour", "jpeg_quality": 85,
        "include_ocr_layer": True,
    },
    "epub": {"embed_images": "Pictures"},
    "text": {"format": "Plain text"},
}
BOOKS = {"export": ["pdf", "epub"], "proofread": True, "mix": "default",
         "limit": None}


def files(fmt: str) -> dict:
    """The settings for files of this kind, for exporters.run."""
    return _with(FILES[fmt], costs.load("settings").get("files", {}).get(fmt))


def set_file(fmt: str, name: str, value) -> None:
    if name not in FILES[fmt]:
        raise ValueError(f"There is no setting {name} for {fmt}.")
    settings = costs.load("settings")
    kept = settings.setdefault("files", {}).setdefault(fmt, {})
    # Nothing in the field: the usual value
    kept.pop(name, None)
    if value is not None and value != "" and value != FILES[fmt][name]:
        kept[name] = value
    costs.save("settings", settings)


def books() -> dict:
    """What is done to a book that is added to the list, for
    agent.book_queue.add."""
    return _with(BOOKS, costs.load("settings").get("books"))


def set_books(options: dict) -> None:
    costs.save("settings", {**costs.load("settings"), "books": {
        name: options[name] for name in BOOKS if name in options}})


def _with(usual: dict, chosen: dict | None) -> dict:
    return {**usual, **{name: value for name, value in (chosen or {}).items()
                        if name in usual}}
