"""List crop anomalies for a processed book.

Reads every ``<page>_transforms.json`` in the book's ``.unshelve`` cache and
reports pages whose crop geometry is far from the book median (suspiciously
small or large text boxes), together with their crop warnings.

Usage:
    python tests/list_crop_anomalies.py "Z:/My Documents/Library/<book>"
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.book.margins import stage_params  # noqa: E402


def main() -> None:
    book = Path(sys.argv[1])
    cache = book / ".unshelve"
    rows = []
    for tf_path in sorted(cache.glob("*_transforms.json")):
        name = tf_path.name.replace("_transforms.json", "")
        transforms = json.loads(tf_path.read_text())
        crop = stage_params(transforms, "crop")
        if not crop:
            continue
        cb = crop.get("crop_box")
        pb = crop.get("page_box")
        if not cb:
            continue
        entry = transforms.get("crop") or {}
        warnings = crop.get("warnings") or entry.get("warnings") or []
        rows.append(
            {
                "name": name,
                "tw": cb[2] - cb[0],
                "th": cb[3] - cb[1],
                "cb": cb,
                "pb": pb,
                "warnings": warnings,
            }
        )

    tws = [r["tw"] for r in rows]
    ths = [r["th"] for r in rows]
    med_w = statistics.median(tws)
    med_h = statistics.median(ths)
    print(f"{len(rows)} pages, median text box {med_w:.0f} x {med_h:.0f}")

    def flag(r):
        tags = []
        if r["tw"] < 0.75 * med_w:
            tags.append("NARROW")
        if r["tw"] > 1.08 * med_w:
            tags.append("WIDE")
        if r["th"] < 0.6 * med_h:
            tags.append("SHORT")
        if r["th"] > 1.08 * med_h:
            tags.append("TALL")
        return tags

    n_flagged = 0
    for r in rows:
        tags = flag(r)
        if not tags:
            continue
        n_flagged += 1
        print(f"\n{r['name']}  [{','.join(tags)}]  text {r['tw']}x{r['th']}  cb={r['cb']}  pb={r['pb']}")
        for w in r["warnings"]:
            print(f"    warn: {w}")
    print(f"\n{n_flagged} flagged pages")

    # warning histogram
    hist: dict[str, int] = {}
    for r in rows:
        for w in set(r["warnings"]):
            key = w.split(";")[0][:70]
            hist[key] = hist.get(key, 0) + 1
    print("\nwarning counts:")
    for k, v in sorted(hist.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main()
