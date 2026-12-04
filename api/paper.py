"""paper/paper.html como datos: secciones (h2/h3) con sus párrafos, tablas y leyendas.

El método del proyecto está en el paper; la app no reescribe su texto: lo lee de acá.
Sólo se usa la biblioteca estándar (html.parser). Las figuras SVG del paper no se
copian: se ofrece el archivo entero en /api/paper/html.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from api.paths import REPO

PAPER = REPO / "paper" / "paper.html"

_cache: dict[str, tuple[float, list[dict]]] = {}


class _Parser(HTMLParser):
    """Recorre el HTML y arma [{level, title, blocks: [{type, text|rows}]}]."""

    BLOCK = {"p", "figcaption", "caption", "li"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[dict] = []
        self._heading: int | None = None
        self._buf: list[str] = []
        self._block: str | None = None
        self._skip = 0  # dentro de <svg>, <style> o <script>
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    # -- texto en línea: <b>/<strong> → **…**, <i>/<em> → *…*
    def handle_starttag(self, tag, attrs):
        if tag in ("svg", "style", "script", "head"):
            self._skip += 1
            return
        if self._skip:
            return
        if tag in ("h1", "h2", "h3"):
            self._heading = int(tag[1])
            self._buf = []
        elif tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag in self.BLOCK and self._table is None:
            self._block = tag
            self._buf = []
        elif tag in ("b", "strong"):
            self._text("**")
        elif tag in ("i", "em"):
            self._text("*")
        elif tag == "br":
            self._text(" ")

    def handle_endtag(self, tag):
        if tag in ("svg", "style", "script", "head"):
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag in ("h1", "h2", "h3") and self._heading:
            self.sections.append({"level": self._heading, "title": _clean("".join(self._buf)), "blocks": []})
            self._heading = None
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(_clean("".join(self._cell)))
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if self._row:
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            if self._table and self.sections:
                self.sections[-1]["blocks"].append({"type": "table", "header": self._table[0], "rows": self._table[1:]})
            self._table = None
        elif tag == self._block:
            text = _clean("".join(self._buf))
            if text and self.sections:
                kind = {"p": "paragraph", "li": "item"}.get(tag, "caption")
                self.sections[-1]["blocks"].append({"type": kind, "text": text})
            self._block = None
        elif tag in ("b", "strong"):
            self._text("**")
        elif tag in ("i", "em"):
            self._text("*")

    def handle_data(self, data):
        if not self._skip:
            self._text(data)

    def _text(self, s: str) -> None:
        if self._cell is not None:
            self._cell.append(s)
        elif self._heading or self._block:
            self._buf.append(s)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def sections(path: Path | None = None) -> list[dict]:
    """Secciones del paper en orden. [] si el archivo no existe."""
    path = path or PAPER
    if not path.exists():
        return []
    mtime = path.stat().st_mtime
    hit = _cache.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    p = _Parser()
    p.feed(path.read_text(encoding="utf-8"))
    _cache[str(path)] = (mtime, p.sections)
    return p.sections


def section(prefix: str, path: Path | None = None) -> dict | None:
    """Primera sección cuyo título empieza con `prefix` (p. ej. '3.2')."""
    return next((s for s in sections(path) if s["title"].startswith(prefix)), None)


def source(prefix: str) -> dict:
    s = section(prefix)
    return {"file": "paper/paper.html", "section": s["title"] if s else None, "key": prefix}


def outline() -> dict:
    secs = sections()
    title = next((s["title"] for s in secs if s["level"] == 1), None)
    return {"exists": PAPER.exists(), "path": "paper/paper.html", "title": title,
            "sections": [s for s in secs if s["level"] > 1]}


def doc_blocks(sec: dict | None) -> list[dict]:
    """Bloques del paper en el formato de api/docs.py (paragraph, list, table) para el front end."""
    out: list[dict] = []
    for b in (sec or {}).get("blocks", []):
        if b["type"] == "item":
            if out and out[-1]["type"] == "list":
                out[-1]["items"].append({"text": b["text"], "children": []})
            else:
                out.append({"type": "list", "ordered": False, "items": [{"text": b["text"], "children": []}]})
        elif b["type"] == "caption":
            out.append({"type": "paragraph", "text": b["text"], "caption": True})
        else:
            out.append(dict(b))
    return out
