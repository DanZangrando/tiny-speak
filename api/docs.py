"""Documentos del proyecto (PLAN_IPA.md, PLAN_DATOS.md, MIGRACION.md) como datos.

La app no escribe contenido científico: lo lee de estos documentos. Cada
sección que la app usa está marcada en el documento con un comentario estable
`<!-- section:<clave> -->` justo antes de su título, así un cambio de título no
rompe nada. Si falta la marca, se busca el título por su número.

El parser entiende sólo lo que usan estos documentos: títulos, párrafos,
listas (con anidamiento), tablas y bloques de código. El texto en línea
(**negrita**, `código`, ~~tachado~~) se entrega tal cual y lo dibuja el front end.
"""
from __future__ import annotations

import re
from pathlib import Path

from api.paths import REPO

DOCS: dict[str, Path] = {
    "plan_ipa": REPO / "PLAN_IPA.md",
    "plan_datos": REPO / "PLAN_DATOS.md",
    "migracion": REPO / "MIGRACION.md",
    "preregistro": REPO / "PREREGISTRO.md",
    "tesis": REPO / "TESIS.md",
    "fonemas": REPO / "FONEMAS.md",
}

# Respaldo si un documento pierde la marca: prefijo del título
FALLBACK_TITLES: dict[tuple[str, str], str] = {
    ("plan_ipa", "hipotesis"): "0. ",
    ("plan_ipa", "jueces"): "0b. ",
    ("plan_ipa", "decisiones"): "1. ",
    ("plan_ipa", "comprobado"): "2. ",
    ("plan_ipa", "fases"): "3. ",
    ("plan_ipa", "opacidad"): "4. ",
    ("plan_ipa", "controles"): "5. ",
    ("plan_ipa", "riesgos"): "6. ",
    ("plan_datos", "resumen"): "Resumen",
    ("plan_datos", "grafemas"): "1. ",
    ("plan_datos", "audio"): "2. ",
    ("plan_datos", "transcripcion"): "3. ",
    ("plan_datos", "pseudopalabras"): "4. ",
    ("plan_datos", "riesgos"): "5. ",
    ("plan_datos", "piloto"): "6. ",
    ("plan_datos", "validacion"): "Validación",
    ("plan_datos", "decisiones"): "7. ",
}

_MARK = re.compile(r"^<!--\s*section:([\w-]+)\s*-->\s*$")
_HEAD = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST = re.compile(r"^(\s*)(?:([-*])|(\d+)\.)\s+(.*)$")
_LABEL = re.compile(r"^\*\*([^*]+?)\*\*:?\s*(.*)$")


# ---------------------------------------------------------------------------
# Bloques
# ---------------------------------------------------------------------------


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [c.strip().replace("\\|", "|") for c in cells]


def _item(text: str, n: int | None) -> dict:
    resolved = "~~" in text
    m = _LABEL.match(text)
    label, body = (m.group(1).strip().rstrip(":"), m.group(2).strip()) if m else (None, text)
    return {"n": n, "text": text, "label": label, "body": body, "resolved": resolved, "children": []}


def parse_blocks(lines: list[str]) -> list[dict]:
    """Párrafos, listas anidadas, tablas y código."""
    blocks: list[dict] = []
    i = 0
    para: list[str] = []

    def flush_para() -> None:
        if para:
            blocks.append({"type": "paragraph", "text": " ".join(x.strip() for x in para)})
            para.clear()

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush_para()
            i += 1
            continue
        if line.strip().startswith("<!--"):
            i += 1
            continue
        if line.startswith("```"):
            flush_para()
            lang = line[3:].strip()
            j = i + 1
            body = []
            while j < len(lines) and not lines[j].startswith("```"):
                body.append(lines[j])
                j += 1
            blocks.append({"type": "code", "lang": lang, "text": "\n".join(body)})
            i = j + 1
            continue
        if line.lstrip().startswith("|"):
            flush_para()
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            header = rows[0]
            body_rows = [r for r in rows[1:] if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
            blocks.append({"type": "table", "header": header, "rows": body_rows})
            continue
        m = _LIST.match(line)
        if m:
            flush_para()
            items, i = _parse_list(lines, i)
            blocks.append(items)
            continue
        para.append(line)
        i += 1
    flush_para()
    return blocks


def _parse_list(lines: list[str], i: int) -> tuple[dict, int]:
    first = _LIST.match(lines[i])
    base = len(first.group(1))
    ordered = first.group(3) is not None
    items: list[dict] = []
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            # una línea en blanco corta la lista salvo que siga otro ítem o una continuación indentada
            j = i + 1
            if j < len(lines) and (m2 := _LIST.match(lines[j])) and len(m2.group(1)) >= base:
                i = j
                continue
            if j < len(lines) and lines[j].startswith(" " * (base + 2)) and lines[j].strip():
                i = j
                continue
            break
        m = _LIST.match(line)
        indent = len(line) - len(line.lstrip())
        if m and len(m.group(1)) == base:
            items.append(_item(m.group(4).strip(), int(m.group(3)) if m.group(3) else None))
            i += 1
            continue
        if m and len(m.group(1)) > base and items:
            sub, i = _parse_list(lines, i)
            items[-1]["children"].append(sub)
            continue
        if indent > base and items:  # continuación del ítem
            it = items[-1]
            it["text"] += " " + line.strip()
            it["body"] += " " + line.strip()
            it["resolved"] = it["resolved"] or "~~" in line
            i += 1
            continue
        break
    return {"type": "list", "ordered": ordered, "items": items}, i


# ---------------------------------------------------------------------------
# Secciones
# ---------------------------------------------------------------------------


def _sections(text: str) -> list[dict]:
    """Secciones planas: {key, title, level, lines}. La clave sale de la marca."""
    out: list[dict] = []
    pending: str | None = None
    cur: dict | None = None
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code:
            mk = _MARK.match(line.strip())
            if mk:
                pending = mk.group(1)
                continue
            hd = _HEAD.match(line)
            if hd:
                cur = {"key": pending, "title": hd.group(2).strip(), "level": len(hd.group(1)), "lines": []}
                out.append(cur)
                pending = None
                continue
        if cur is not None:
            cur["lines"].append(line)
        elif not out:
            out.append({"key": "_intro", "title": "", "level": 0, "lines": [line]})
            cur = out[-1]
    return out


def read_doc(doc: str) -> str | None:
    path = DOCS.get(doc)
    if not path or not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def doc_title(doc: str) -> str | None:
    text = read_doc(doc)
    if text is None:
        return None
    for line in text.splitlines():
        hd = _HEAD.match(line)
        if hd and len(hd.group(1)) == 1:
            return hd.group(2).strip()
    return None


def doc_intro(doc: str) -> list[dict]:
    """Bloques entre el título del documento y su primera sección."""
    text = read_doc(doc)
    if text is None:
        return []
    secs = _sections(text)
    for s in secs:
        if s["level"] == 1:
            return parse_blocks(s["lines"])
    return []


def section(doc: str, key: str) -> dict | None:
    """Una sección con sus subsecciones, o None si el documento o la sección no existen."""
    text = read_doc(doc)
    if text is None:
        return None
    secs = _sections(text)
    idx = next((k for k, s in enumerate(secs) if s["key"] == key), None)
    if idx is None:
        prefix = FALLBACK_TITLES.get((doc, key))
        if prefix:
            idx = next((k for k, s in enumerate(secs) if s["level"] >= 2 and s["title"].startswith(prefix)), None)
    if idx is None:
        return None
    head = secs[idx]
    children = []
    j = idx + 1
    while j < len(secs) and secs[j]["level"] > head["level"]:
        if secs[j]["level"] == head["level"] + 1:
            children.append({"key": secs[j]["key"], "title": secs[j]["title"], "blocks": parse_blocks(secs[j]["lines"])})
        j += 1
    return {"doc": doc, "file": DOCS[doc].name, "key": key, "title": head["title"],
            "blocks": parse_blocks(head["lines"]), "children": children}


def full(doc: str) -> dict | None:
    """Documento entero: título, introducción y cada sección marcada con sus subsecciones."""
    text = read_doc(doc)
    if text is None:
        return None
    keys = [s["key"] for s in _sections(text) if s["key"] and s["key"] != "_intro" and s["level"] == 2]
    return {"doc": doc, "file": DOCS[doc].name, "title": doc_title(doc), "intro": doc_intro(doc),
            "sections": [section(doc, k) for k in keys]}


def all_sections(doc: str) -> list[dict]:
    text = read_doc(doc)
    if text is None:
        return []
    return [{"key": s["key"], "title": s["title"], "level": s["level"]} for s in _sections(text) if s["level"] >= 2]


# ---------------------------------------------------------------------------
# Ayudas para las vistas
# ---------------------------------------------------------------------------


def first(blocks: list[dict], type_: str) -> dict | None:
    return next((b for b in blocks if b["type"] == type_), None)


def lists(blocks: list[dict]) -> list[dict]:
    return [b for b in blocks if b["type"] == "list"]


def strip_md(text: str) -> str:
    return re.sub(r"\*\*|~~|`", "", text)
