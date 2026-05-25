"""Flask route for serving cached thumbnails.

Thumbnails are served as real HTTP images (/thumb/<filename>) rather than
being base64-embedded in Dash callback responses.  This keeps callbacks fast:
the page-strip callback only stats each file (cheap) to decide whether a thumb
is ready, then hands the URL to the <img> tag; the browser fetches each image
in a separate HTTP request handled by Flask.
"""
from __future__ import annotations
from pathlib import Path

# Module-level mutable: the cache directory for the currently-open project.
# Set by project_callbacks when a project is loaded; read by the Flask route.
# This is safe for a single-user local Dash app.
_current_cache_dir: Path | None = None


def set_cache_dir(cache_dir: Path | None) -> None:
    """Called by project_callbacks when a project is opened."""
    global _current_cache_dir
    _current_cache_dir = cache_dir


def get_current_cache_dir() -> Path | None:
    return _current_cache_dir


def register_thumb_route(flask_server) -> None:
    """Register ``GET /thumb/<filename>`` on *flask_server*.

    *filename* is the original image filename (e.g. ``scan_001.jpg``).
    The route resolves it to the corresponding ``_thumb.jpg`` inside the
    cache directory and streams it back with appropriate headers.
    """
    from flask import send_file, abort

    @flask_server.route("/thumb/<path:filename>")
    def serve_thumbnail(filename: str):
        cache_dir = _current_cache_dir
        if cache_dir is None:
            abort(404)
        # Use only the stem so that any path-traversal sequences in the URL
        # (e.g. "../../evil") are stripped to just the base name.
        stem = Path(filename).stem
        thumb_path = cache_dir / f"{stem}_thumb.jpg"
        if not thumb_path.exists():
            abort(404)
        return send_file(
            str(thumb_path.resolve()),
            mimetype="image/jpeg",
            max_age=0,          # thumbnails can be regenerated; don't cache
            conditional=True,   # honour If-Modified-Since for free revalidation
        )
