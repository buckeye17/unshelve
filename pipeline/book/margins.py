"""Book-level margin normalisation.

A book has one physical page size and one margin design, but the crop and
margin stages work strictly per page, so per-page noise in the detected
paper box translates directly into page-to-page variance in canvas size
and text placement (measured on fully processed books: canvas-width sd
~100 px, margin sd up to ~7 % of the page).

This pass exploits the redundancy: it reads every page's crop geometry
(text box + detected paper box, both in the deskewed scan's pixel frame,
which is a constant physical scale across one book's scans), derives the
book's *design* — robust page size, text-block size, and vertical
placement — and re-derives each page's margin padding from that design:

- every page gets the same canvas (the median detected paper size);
- text columns are centred horizontally (a page number set beside the
  column does not count). The detected side gaps cannot
  support anything finer: on real camera scans the paper is clipped by
  the frame on most sides (measured 48–100 % per side on two full
  books), so per-page gaps measure camera framing, not the book's
  margin design;
- full pages get the book's median vertical placement (top share of the
  whitespace), so running heads line up; short pages (chapter ends,
  part titles) keep their own vertical placement, proportionally;
- pages cropped to bare paper (blanks) get a clean canvas of exactly the
  book page size.

Every page therefore comes out with an identical canvas, so the scale
stage maps all of them to identical final dimensions.

Like the other book passes this is not a registry stage: it runs once
after a batch (see runner.process_all), rewrites the margin stage's
``pad_px`` per page, and re-renders the cheap tail of the pipeline
(enhance → margin → scale → binarize are parameter replays) from the
cached crop image. The design is also written into the margin stage's
config as ``book_design``, which ``reconstruct_margins.compute`` honours
— so later batch runs and single-page edits produce normalised pads
directly and the pass finds nothing left to do.
"""
from __future__ import annotations

import re
import statistics
from pathlib import Path

# Pages whose text box is at least this fraction of the book's median text
# size count as "full" width/height and take the book design exactly.
_FULL_FRAC = 0.9
# Minimum pages with usable crop geometry for a design to exist at all.
_MIN_CONTRIBUTORS = 6
# Stored pads within this many pixels of the target (every side) are left
# alone, and a recomputed design within this of the stored one is replaced
# by the stored one — median jitter must not re-render a whole book.
_PAD_TOL = 2


def page_parity(filename: str) -> str:
    """ "odd"/"even" from the scan filename's trailing number (scan order
    parity ⇔ recto/verso), or "all" when the name carries no number."""
    digits = re.findall(r"\d+", Path(filename).name)
    return ("even", "odd")[int(digits[-1]) % 2] if digits else "all"


def stage_params(transforms: dict, stage: str) -> dict:
    """A stage's params from cached transforms in either format
    (ToolResult dicts, key "tool_name", or store dicts, key "tool")."""
    entry = (transforms or {}).get(stage) or {}
    return entry.get("params") or {}


def _crop_geometry(crop_params: dict) -> dict | None:
    cb, pb = crop_params.get("crop_box"), crop_params.get("page_box")
    if not cb or not pb or len(cb) != 4 or len(pb) != 4:
        return None
    tw, th = cb[2] - cb[0], cb[3] - cb[1]
    pw, ph = pb[2] - pb[0], pb[3] - pb[1]
    if tw <= 0 or th <= 0 or pw <= 0 or ph <= 0:
        return None
    # The text column inside the box: narrower than the box when a page
    # number stands beside the text (absent for other tools, or stale after a
    # manual crop, so clamp it and fall back to the whole box).
    left, right = crop_params.get("column_x") or (cb[0], cb[2])
    left, right = max(left, cb[0]), min(right, cb[2])
    if right <= left:
        left, right = cb[0], cb[2]
    return {
        "text_w": tw, "text_h": th, "page_w": pw, "page_h": ph,
        "column": [left - cb[0], right - cb[0]],
        "gaps": [max(0, cb[0] - pb[0]), max(0, cb[1] - pb[1]),
                 max(0, pb[2] - cb[2]), max(0, pb[3] - cb[3])],
        # The crop stage's blank path crops to the paper itself
        "blankish": [int(v) for v in cb] == [int(v) for v in pb],
    }


def book_design(named_transforms: list[tuple[str, dict]]) -> dict | None:
    """Derive the book's page size and layout design from (filename,
    cached transforms) pairs. None when too few pages carry usable
    geometry (e.g. a pamphlet of title pages)."""
    geoms = []
    for _filename, tf in named_transforms:
        g = _crop_geometry(stage_params(tf, "crop"))
        if g is None or g["blankish"]:
            continue
        geoms.append(g)
    if len(geoms) < _MIN_CONTRIBUTORS:
        return None

    def column_w(g: dict) -> int:
        return g["column"][1] - g["column"][0]

    med_tw = statistics.median(column_w(g) for g in geoms)
    med_th = statistics.median(g["text_h"] for g in geoms)
    full = [g for g in geoms
            if column_w(g) >= _FULL_FRAC * med_tw
            and g["text_h"] >= _FULL_FRAC * med_th] or geoms

    # Vertical placement of a full text block: median share of the
    # whitespace that sits above it (running head vs. footer balance).
    shares = [g["gaps"][1] / (g["gaps"][1] + g["gaps"][3]) for g in full
              if g["gaps"][1] + g["gaps"][3] > 0]
    v_share = statistics.median(shares) if shares else 0.5

    return {
        "canvas": [round(statistics.median(g["page_w"] for g in geoms)),
                   round(statistics.median(g["page_h"] for g in geoms))],
        "text_w": round(med_tw), "text_h": round(med_th),
        "v_share": round(v_share, 4),
        "pages_used": len(full),
    }


def pads_for_page(design: dict, crop_params: dict) -> list[int] | None:
    """[left, top, right, bottom] margin padding (crop-frame pixels) that
    places this page's text block on the book's canvas per the design.
    None when the page has no crop geometry."""
    g = _crop_geometry(crop_params)
    if g is None:
        return None
    W, H = design["canvas"]
    tw, th = g["text_w"], g["text_h"]

    # Horizontal: the text column centred (bare paper included), so a page
    # number beside it does not push the text off centre. A text box wider
    # than the canvas (a failed crop) gets zero pads: never crop content here.
    col_l, col_r = g["column"]
    pad_l = int((W - (col_r - col_l)) // 2 - col_l)
    pad_l = min(max(0, pad_l), max(0, W - tw))
    pad_r = max(0, W - tw - pad_l)

    if g["blankish"]:
        pad_t = max(0, (H - th) // 2)
    elif th >= _FULL_FRAC * design["text_h"]:
        pad_t = int(round(design.get("v_share", 0.5) * max(0, H - th)))
    else:
        # Short page: keep its own vertical placement, proportionally
        # (chapter-end text stays at the top, a centred half-title stays
        # centred), on the book canvas.
        own_t, own_b = g["gaps"][1], g["gaps"][3]
        share = own_t / (own_t + own_b) if own_t + own_b > 0 else 0.5
        pad_t = int(round(share * max(0, H - th)))
    pad_t = min(max(pad_t, 0), max(0, H - th))

    return [pad_l, pad_t, pad_r, max(0, H - th - pad_t)]


def pads_close(a, b, tol: int = _PAD_TOL) -> bool:
    return (bool(a) and bool(b) and len(a) == len(b)
            and all(abs(int(x) - int(y)) <= tol for x, y in zip(a, b)))


def designs_close(a: dict | None, b: dict | None, tol: int = _PAD_TOL) -> bool:
    """True when two designs differ only by median jitter — reusing the
    stored one then keeps already-rendered pages' pads stable."""
    if not a or not b:
        return False
    try:
        return (pads_close(a["canvas"], b["canvas"], tol)
                and abs(a["text_w"] - b["text_w"]) <= tol
                and abs(a["text_h"] - b["text_h"]) <= tol
                and abs(a.get("v_share", 0.5) - b.get("v_share", 0.5)) <= 0.01)
    except (KeyError, TypeError):
        return False


def normalization_plan(page_tf: list[tuple[dict, dict]],
                       stage_configs: list[dict],
                       ) -> tuple[dict | None, list[tuple[int, str, list[int]]]]:
    """Decide what the margin pass should do.

    *page_tf* pairs each page dict (with "index"/"filename") with its
    cached transforms. Returns (design, todo): the design to apply (the
    stage config's stored ``book_design`` wins over a recomputed one that
    only drifted by median jitter) and, per page whose pads must change,
    (index, filename, new pad_px). Pages whose margin stage never ran,
    was placed by hand, or already sits on the design are left alone.
    """
    design = book_design([(p["filename"], tf) for p, tf in page_tf])
    if design is None:
        return None, []
    margin_cfg = next((c for c in stage_configs
                       if c.get("stage") == "margin"), None)
    prev = ((margin_cfg or {}).get("params") or {}).get("book_design")
    if prev and designs_close(prev, design):
        design = prev

    todo = []
    for page, tf in page_tf:
        entry = tf.get("margin") or {}
        pad_now = (entry.get("params") or {}).get("pad_px")
        if not pad_now or entry.get("manual_override"):
            continue
        pad = pads_for_page(design, stage_params(tf, "crop"))
        if pad is None or pads_close(pad_now, pad):
            continue
        todo.append((page["index"], page["filename"], pad))
    return design, todo


# ── Per-page tail re-render (runs in a worker process) ────────────────────────

def _tool_for(tf: dict, stage: str, cfg_by_stage: dict):
    from pipeline.registry import get_tool
    entry = tf.get(stage) or {}
    name = entry.get("tool") or entry.get("tool_name") \
        or (cfg_by_stage.get(stage) or {}).get("tool_name")
    return get_tool(stage, name) if name else None


def renormalize_page(input_dir: str | Path, filename: str, pad_px: list[int],
                     stage_configs: list[dict]) -> dict:
    """Re-render one page's pipeline tail with the normalised margin pads.

    The stages are parameter replays from the cached transforms — nothing
    before the margin stage is recomputed: the cached crop image (or, when
    absent, the raw scan with the stored orientation…crop params replayed)
    is enhanced, padded with *pad_px*, rescaled (the scale target is
    recomputed, since the canvas changed) and binarised with the stored
    params. Saves the processed image, thumbnail and updated transforms;
    returns {"pad_px", "scale_params", "size"}.
    """
    from store.cache import ImageCache, load_image
    from config import images_dir

    input_dir = Path(input_dir)
    cache = ImageCache(input_dir / ".unshelve")
    tf = cache.load_transforms(filename)
    if not tf or not (tf.get("margin") or {}).get("params"):
        raise ValueError(f"{filename}: no cached margin transforms")
    cfg_by_stage = {c["stage"]: c for c in stage_configs}
    # A manual value kept for a stage that is switched off is not applied
    all_tf, tf = tf, {s: e for s, e in tf.items()
                      if (e or {}).get("enabled", True)}

    current = cache.load_image(cache.stage_path(filename, "crop"))
    if current is None:
        current = load_image(images_dir(input_dir) / filename)
        for stage in ("orientation", "deskew", "dewarp", "crop"):
            entry = tf.get(stage) or {}
            tool = _tool_for(tf, stage, cfg_by_stage)
            if tool and entry.get("params"):
                current = tool["apply"](current, {"params": entry["params"]})

    entry = tf.get("enhance") or {}
    tool = _tool_for(tf, "enhance", cfg_by_stage)
    if tool and entry.get("params"):
        current = tool["apply"](current, {"params": entry["params"]})

    m_params = dict(tf["margin"].get("params") or {})
    m_params["pad_px"] = [int(v) for v in pad_px]
    current = _tool_for(tf, "margin", cfg_by_stage)["apply"](
        current, {"params": m_params})
    tf["margin"]["params"] = m_params

    scale_params = None
    entry = tf.get("scale") or {}
    tool = _tool_for(tf, "scale", cfg_by_stage)
    if tool and entry.get("params"):
        if entry.get("manual_override"):
            scale_params = entry["params"]
        else:
            cfg = cfg_by_stage.get("scale") or {}
            scale_params = dict(tool["compute"](
                current, dict(cfg.get("params") or {})).get("params", {}))
        current = tool["apply"](current, {"params": scale_params})
        tf["scale"]["params"] = scale_params

    entry = tf.get("binarize") or {}
    tool = _tool_for(tf, "binarize", cfg_by_stage)
    if tool and entry.get("params"):
        current = tool["apply"](current, {"params": entry["params"]})

    cache.save_image(cache.processed_path(filename), current)
    cache.save_thumbnail(filename, current)
    cache.save_transforms(filename, all_tf)
    # Per-stage cache images from an earlier manual edit are stale now
    for stage in ("margin", "scale", "binarize"):
        p = cache.stage_path(filename, stage)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass

    h, w = current.shape[:2]
    return {"pad_px": m_params["pad_px"], "scale_params": scale_params,
            "size": [w, h]}
