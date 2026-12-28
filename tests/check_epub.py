"""Check EPUB files: well-formed, every link leads somewhere, every footnote
is linked both ways.

    uv run python tests/check_epub.py <book.epub> ... [--text]

With --text the chapters are listed with the beginning of their text. Ends
with an error when something is wrong with a file.
"""
from __future__ import annotations

import argparse
import posixpath
import sys
import zipfile
from pathlib import Path

from lxml import etree

XHTML = "{http://www.w3.org/1999/xhtml}"
OPS = "{http://www.idpf.org/2007/ops}"
OPF = "{http://www.idpf.org/2007/opf}"


def check_epub(path) -> tuple[list[str], dict]:
    """(what is wrong with the file, what is in it)"""
    wrong: list[str] = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if names[0] != "mimetype" \
                or z.read("mimetype") != b"application/epub+zip":
            wrong.append("mimetype is not the first file")
        if len(set(names)) != len(names):
            wrong.append("a file is there twice")
        container = etree.fromstring(z.read("META-INF/container.xml"))
        opf_name = container.find(".//{*}rootfile").get("full-path")
        opf = etree.fromstring(z.read(opf_name))
        base = posixpath.dirname(opf_name)
        items = {item.get("id"): item for item in opf.iter(OPF + "item")}
        files = {posixpath.join(base, item.get("href")): item
                 for item in items.values()}
        wrong += [f"{name} is not in the file" for name in files
                  if name not in names]
        wrong += [f"{name} is not in the manifest" for name in names
                  if name not in files and name != opf_name
                  and name != "mimetype" and not name.startswith("META-INF/")]
        for ref in opf.iter(OPF + "itemref"):
            if ref.get("idref") not in items:
                wrong.append(f"spine names {ref.get('idref')}, not there")
        pages = {}
        for name, item in files.items():
            if item.get("media-type") in ("application/xhtml+xml",
                                          "application/x-dtbncx+xml") \
                    and name in names:
                try:
                    pages[name] = etree.fromstring(z.read(name))
                except etree.XMLSyntaxError as error:
                    wrong.append(f"{name}: {error}")
    ids = {}
    for name, page in pages.items():
        found = [e.get("id") for e in page.iter() if e.get("id")]
        ids[name] = set(found)
        wrong += [f"{name}: id {i} is there twice"
                  for i in ids[name] if found.count(i) > 1]
    for name, page in pages.items():
        for element in page.iter():
            for attribute in ("href", "src"):
                link = element.get(attribute)
                if not link or ":" in link:
                    continue
                file, _, anchor = link.partition("#")
                target = posixpath.normpath(posixpath.join(
                    posixpath.dirname(name), file)) if file else name
                if target not in files:
                    wrong.append(f"{name}: {link} leads nowhere")
                elif anchor and anchor not in ids.get(target, ()):
                    wrong.append(f"{name}: {link} has no such place")
    refs = [(name, e) for name, page in pages.items()
            for e in page.iter(XHTML + "a") if e.get(OPS + "type") == "noteref"]
    notes = [(name, e) for name, page in pages.items()
             for e in page.iter(XHTML + "aside")
             if e.get(OPS + "type") == "footnote"]
    linked = {(name, e.get("href")[1:]) for name, e in refs}
    wrong += [f"{name}: note {e.get('id')} has no mark in the text"
              for name, e in notes if (name, e.get("id")) not in linked]
    nav = next((page for name, page in pages.items()
                if "nav" in (files[name].get("properties") or "")), None)
    toc = [] if nav is None else [
        " ".join(a.itertext()) for part in nav.iter(XHTML + "nav")
        if part.get(OPS + "type") == "toc" for a in part.iter(XHTML + "a")]
    if not toc:
        wrong.append("no list of chapters")
    documents = {name: page for name, page in pages.items() if page is not nav
                 and page.tag == XHTML + "html"}
    return wrong, {
        "chapters": toc, "files": documents, "footnotes": len(notes),
        "pictures": sum(1 for page in documents.values()
                        for _ in page.iter(XHTML + "img")),
        "pages": sum(1 for page in documents.values() for e in page.iter()
                     if e.get(OPS + "type") == "pagebreak")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("epub", nargs="+", type=Path)
    parser.add_argument("--text", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    bad = 0
    for path in args.epub:
        wrong, found = check_epub(path)
        bad += bool(wrong)
        print(f"{path.name}: {len(found['chapters'])} chapters, "
              f"{found['footnotes']} linked footnotes, {found['pictures']} "
              f"pictures, {found['pages']} numbered pages; "
              + (f"{len(wrong)} faults" if wrong else "no faults"))
        for line in wrong[:20]:
            print("   ", line)
        if args.text:
            for title in found["chapters"]:
                print("  ", title)
            for name, page in found["files"].items():
                text = " ".join("".join(page.find(XHTML + "body").itertext())
                                .split())
                print(f"  {name}: {len(text)} characters: {text[:80]}")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
