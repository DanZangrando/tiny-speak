"""El proyecto como datos para la app: hipótesis, método, fases, decisiones y datos nuevos.

Todo el contenido científico sale de los documentos (PLAN_IPA.md, PLAN_DATOS.md,
MIGRACION.md, pipeline.yaml) o de archivos de datos y experimentos. Acá sólo se
eligen secciones, se estructuran y se dice de dónde sale cada cosa. Los datos que
generan otros agentes (vocabulario, opacidad, audio Piper, calidad de voces) se
leen si existen y, si no, se dice "pendiente": nada depende de que estén.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from api import docs
from api.paths import REPO
from api.states import LANGUAGE_ORDER, phase_state

LEXICON = REPO / "data" / "lexicon"
AUDIOS = REPO / "data" / "audios"
OPACITY_JSON = REPO / "experiments" / "opacity" / "opacity.json"
VOICES_JSON = REPO / "experiments" / "voices" / "quality.json"
VOICE_REGISTRY = REPO / "data" / "voices" / "registry.json"
PILOT = REPO / "experiments" / "pilot_piper"
PREREGISTRO = REPO / "PREREGISTRO.md"


def _rel(p: Path) -> str:
    """Ruta relativa al repo para mostrar (nunca una ruta de esta PC)."""
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return p.name


def _src(doc: str, key: str) -> dict:
    s = docs.section(doc, key)
    return {"file": docs.DOCS[doc].name, "section": s["title"] if s else None, "key": key}


# ---------------------------------------------------------------------------
# Diagrama del proceso (rótulos y estructura; el texto de cada paso sale de paper/paper.html §3)
# ---------------------------------------------------------------------------

# pathway: visual (--ink), auditivo (--sound), lexico (--lexicon)
# role: entrada | aprende | juez | representacion
PROCESS_NODES: list[dict] = [
    {"id": "letter", "title": "Letra suelta", "sub": "imagen de una letra, sin la palabra", "pathway": "visual", "role": "entrada",
     "step": "letters"},
    {"id": "eyes", "title": "TinyEyes", "sub": "paso 2: imagen de una letra → sonido imaginado por regla", "pathway": "visual",
     "role": "aprende", "step": "train_eyes"},
    {"id": "phon", "title": "Sonidos imaginados", "sub": "uno por letra, en el espacio del juez de fonemas", "pathway": "auditivo",
     "role": "representacion"},
    {"id": "reader", "title": "TinyReader", "sub": "paso 3: serie de sonidos imaginados → palabra", "pathway": "lexico",
     "role": "aprende", "step": "train_reader"},
    {"id": "word", "title": "Palabra imaginada", "sub": "una imagen auditiva, en el espacio del juez de palabras", "pathway": "lexico",
     "role": "representacion"},
    {"id": "audio_ph", "title": "Audio real", "sub": "fonemas: cortes de Piper y de MSWC", "pathway": "auditivo", "role": "entrada",
     "step": "audio"},
    {"id": "judge1", "title": "TinyEars-Fonemas", "sub": "paso 1: mel de un fonema → fonema", "pathway": "auditivo", "role": "juez",
     "frozen": True, "step": "train_ears_phonemes"},
    {"id": "audio_w", "title": "Audio real", "sub": "palabras: Piper y MSWC", "pathway": "auditivo", "role": "entrada", "step": "audio"},
    {"id": "judge2", "title": "TinyEars-Palabras", "sub": "paso 1: mel de una palabra → palabra", "pathway": "auditivo", "role": "juez",
     "frozen": True, "step": "train_ears_words"},
]

PROCESS_EDGES: list[dict] = [
    {"from": "letter", "to": "eyes", "kind": "flow"},
    {"from": "eyes", "to": "phon", "kind": "flow"},
    {"from": "phon", "to": "reader", "kind": "flow", "label": "serie"},
    {"from": "reader", "to": "word", "kind": "flow"},
    {"from": "audio_ph", "to": "judge1", "kind": "train", "label": "se entrena primero"},
    {"from": "audio_w", "to": "judge2", "kind": "train", "label": "se entrena primero"},
    {"from": "judge1", "to": "phon", "kind": "judge", "label": "¿es el sonido por regla?"},
    {"from": "judge2", "to": "word", "kind": "judge", "label": "¿es la palabra?"},
]

# Subsecciones del paper que describen cada paso del modelo
PAPER_STEPS = ("3.1", "3.2", "3.3", "3.4")


def process() -> dict:
    """Diagrama + los pasos del modelo tal como los describe el paper (§3.1–3.4)."""
    from api import paper

    steps, losses = [], []
    for i, key in enumerate(PAPER_STEPS, start=1):
        sec = paper.section(key)
        if not sec:
            continue
        label = re.sub(r"^\d+\.\d+\s+", "", sec["title"])
        paras = [b["text"] for b in sec["blocks"] if b["type"] == "paragraph"]
        blocks = paper.doc_blocks(sec)
        first = next((b for b in blocks if b["type"] == "paragraph" and not b.get("caption")), None)
        steps.append({"n": i, "key": key, "label": label, "body": first["text"] if first else "",
                      "children": [b for b in blocks if b is not first and not b.get("caption")]})
        for p in paras:
            for sent in re.split(r"(?<=\.)\s+", p):
                if re.search(r"\bpérdida\b", sent, re.I):
                    losses.append({"module": label, "text": sent})
    intro = paper.section("3. El modelo")
    return {"nodes": PROCESS_NODES, "edges": PROCESS_EDGES, "steps": steps, "losses": losses,
            "intro": next((b["text"] for b in (intro or {}).get("blocks", []) if b["type"] == "paragraph"), None),
            "source": paper.source("3. El modelo")}


# ---------------------------------------------------------------------------
# Hipótesis
# ---------------------------------------------------------------------------


def paper_hypothesis() -> dict | None:
    """La hipótesis tal como la escribe el paper (§6.2) y sus predicciones secundarias (§6.3)."""
    from api import paper

    main, pred = paper.section("6.2"), paper.section("6.3")
    if not main:
        return None
    return {"title": main["title"], "blocks": paper.doc_blocks(main), "source": paper.source("6.2"),
            "predictions": {"title": pred["title"], "blocks": paper.doc_blocks(pred), "source": paper.source("6.3")} if pred else None}


def hypothesis() -> dict:
    sec = docs.section("plan_ipa", "hipotesis")
    if not sec:
        return {"available": False}
    paras = [b["text"] for b in sec["blocks"] if b["type"] == "paragraph"]
    table = docs.first(sec["blocks"], "table")
    statements = []
    for lst in docs.lists(sec["blocks"]):
        statements += lst["items"]

    def by_label(prefix: str) -> dict | None:
        return next((s for s in statements if (s["label"] or "").startswith(prefix)), None)

    effect = next((p for p in paras if p.startswith("**Efecto ortográfico")), None)
    decision = next((d for d in decisions()["items"] if "H1" in d["text"] and "H2" in d["text"]), None)
    return {
        "available": True,
        "question": paras[0] if paras else None,
        "context": paras[1] if len(paras) > 1 else None,
        "variants": table,
        "effect": effect,
        "h2": by_label("H2"),
        "h1": by_label("H1"),
        "prediction": by_label("Predicción"),
        "conclusion": by_label("Conclusión"),
        "decision": decision,
        "opacity_definition": _opacity_definition(),
        "source": _src("plan_ipa", "hipotesis"),
        "paper": paper_hypothesis(),
    }


def _opacity_definition() -> dict | None:
    sec = docs.section("plan_ipa", "opacidad")
    if not sec:
        return None
    lst = docs.first(sec["blocks"], "list")
    return {"items": (lst or {}).get("items", []), "source": _src("plan_ipa", "opacidad")}


# ---------------------------------------------------------------------------
# Método
# ---------------------------------------------------------------------------


def method() -> dict:
    """El método del paper (§3 modelo, §4 materiales, §5 procedimiento, §6 medidas) y los
    controles de PLAN_IPA.md §5. El texto no se reescribe: se lee de los documentos."""
    from api import paper

    ctl = docs.section("plan_ipa", "controles")
    out: dict = {"process": process(), "paper": paper.outline()["exists"]}
    proc = out["process"]
    out["intro"] = proc.get("intro")
    cond = paper.section("3.4")
    out["conditions"] = next((b for b in (cond or {}).get("blocks", []) if b["type"] == "table"), None)
    out["sections"] = [{"title": s["title"], "blocks": paper.doc_blocks(s), "source": paper.source(s["title"].split(" ")[0])}
                       for key in ("4.1", "4.2", "4.3", "5.", "6.1", "6.2", "6.3", "6.4")
                       if (s := paper.section(key))]
    if ctl:
        out["controls"] = docs.first(ctl["blocks"], "table")
    out["opacity"] = _opacity_definition()
    out["sources"] = [paper.source("3. El modelo"), paper.source("3.4"), _src("plan_ipa", "controles")]
    return out


# ---------------------------------------------------------------------------
# Decisiones y fases
# ---------------------------------------------------------------------------


def _decision_items(doc: str, key: str, prefix: str) -> list[dict]:
    sec = docs.section(doc, key)
    if not sec:
        return []
    out = []
    for lst in docs.lists(sec["blocks"]):
        for it in lst["items"]:
            open_part = re.sub(r"~~.*?~~", "", it["text"])
            pending = "¿" in open_part
            out.append({"id": f"{prefix}-{it['n']}", "n": it["n"], "text": it["text"], "file": docs.DOCS[doc].name,
                        "state": "decision" if pending else "hecho", "partly_resolved": it["resolved"] and pending})
    return out


def decisions() -> dict:
    items = _decision_items("plan_ipa", "decisiones", "ipa") + _decision_items("plan_datos", "decisiones", "datos")
    return {"items": items, "pending": sum(1 for d in items if d["state"] == "decision"),
            "sources": [_src("plan_ipa", "decisiones"), _src("plan_datos", "decisiones")]}


# Qué tiene que existir y qué pasos de pipeline.yaml componen cada fase. Es
# estructura (rutas y ids), no ciencia: el estado de control y lo que falta salen
# de pipeline.yaml (control.status / control.detail) y de las decisiones de los
# documentos.
PHASE_EVIDENCE: dict[str, list[str]] = {
    "F1": [f"data/lexicon/{lang}/vocab.tsv" for lang in LANGUAGE_ORDER] + ["experiments/opacity/opacity.json", "PREREGISTRO.md"],
    "F2": ["experiments/pilot_piper/boundary_summary.csv"]
          + [f"data/audios/{lang}/{kind}/index.tsv" for lang in LANGUAGE_ORDER for kind in ("words", "phonemes")]
          + ["experiments/voices/quality.json"],
}
PHASE_NODES: dict[str, list[str]] = {
    "F1": ["t_ipa", "t_align", "p_vocab", "t_opacity"],
    "F2": ["t_voices", "p_piper_words", "p_piper_phon"],
    "F6": ["t_transp"],
}
# Fase a la que afectan las decisiones de cada documento cuando el título de la
# sección no lo dice ("bloquean la fase N") y el ítem no nombra una fase (F3…).
DECISION_DEFAULT_PHASE = {"plan_ipa": "F1", "plan_datos": "F2"}

# Oraciones de control.detail que dicen lo que falta
_MISSING_RE = re.compile(r"^(Falta|Faltan|No cumple)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.])\s+(?=[A-ZÁÉÍÓÚÑ¿≥])", text or "") if x.strip()]


def _missing_short(sentence: str) -> str:
    """'Falta el patrón oro: 30 palabras…' → 'patrón oro'; 'No cumple ≥ 20 tokens…: es 16/24' → '≥ 20 tokens…'."""
    head = re.split(r"[:.(]", sentence, maxsplit=1)[0].strip()
    head = re.sub(r"^(Faltan?|No cumple)\s+", "", head, flags=re.I)
    head = re.sub(r"^(la|el|los|las)\s+", "", head, flags=re.I)
    return head


def _decision_phases() -> dict[str, list[str]]:
    """Decisión → fases que afecta, leído de los documentos."""
    out: dict[str, list[str]] = {}
    for doc, prefix in (("plan_ipa", "ipa"), ("plan_datos", "datos")):
        sec = docs.section(doc, "decisiones")
        if not sec:
            continue
        m = re.search(r"fase\s+(\d+)", sec.get("title") or "", re.I)
        default = f"F{m.group(1)}" if m else DECISION_DEFAULT_PHASE.get(doc)
        for lst in docs.lists(sec["blocks"]):
            for it in lst["items"]:
                named = sorted(set(re.findall(r"\bF(\d)\b", it["text"])))
                # si el ítem nombra fases (p. ej. "(F7)"), afecta a esas; si no, a la del título
                out[f"{prefix}-{it['n']}"] = [f"F{n}" for n in named] if named else ([default] if default else [])
    return out


def _phase_controls(node_ids: list[str], nodes: dict[str, dict]) -> list[dict]:
    from api.pipeline_info import node_control

    out = []
    for nid in node_ids:
        n = nodes.get(nid)
        if not n:
            continue
        ctl = node_control(n)
        detail = (ctl or {}).get("detail", "")
        missing = [{"text": x, "short": _missing_short(x)} for x in _sentences(detail) if _MISSING_RE.match(x)]
        out.append({"node": nid, "label": n.get("label", nid), "control": ctl, "missing": missing})
    return out


def phases() -> dict:
    from api.pipeline_info import load_pipeline, nodes_by_id

    sec = docs.section("plan_ipa", "fases")
    if not sec:
        return {"available": False, "phases": []}
    code = docs.first(sec["blocks"], "code")
    found: list[dict] = []
    cur = None
    for b in sec["blocks"]:
        if b["type"] == "paragraph":
            m = re.match(r"^\*\*(F\d+)\.\s*(.+?)\*\*\s*(.*)$", b["text"])
            if m:
                cur = {"id": m.group(1), "title": m.group(2).rstrip("."), "lead": m.group(3), "blocks": []}
                found.append(cur)
                continue
        if cur is not None and b["type"] != "code":
            cur["blocks"].append(b)
    # F0 no tiene párrafo propio: su nombre sale del diagrama de fases
    if code and not any(p["id"] == "F0" for p in found):
        m = re.search(r"F0\s+([^─┬>]+)", code["text"])
        if m:
            found.insert(0, {"id": "F0", "title": m.group(1).strip(), "lead": "", "blocks": []})
    dec = decisions()
    dec_phases = _decision_phases()
    nodes = nodes_by_id(load_pipeline())
    for p in found:
        ev = [{"path": path, "exists": (REPO / path).exists()} for path in PHASE_EVIDENCE.get(p["id"], [])]
        controls = _phase_controls(PHASE_NODES.get(p["id"], []), nodes)
        pending = [{"id": d["id"], "n": d["n"], "file": d["file"], "text": d["text"]} for d in dec["items"]
                   if d["state"] == "decision" and p["id"] in dec_phases.get(d["id"], [])]
        p["evidence"] = ev
        p["controls"] = controls
        p["decisions"] = pending
        missing_ctl = [m["short"] for c in controls for m in c["missing"]]
        not_validated = [c for c in controls if (c["control"] or {}).get("key") != "validado"]
        n = sum(e["exists"] for e in ev)
        if p["id"] == "F0":
            state = "decision" if dec["pending"] else "hecho"
            p["note"] = f"{dec['pending']} decisiones pendientes de {len(dec['items'])}"
            p["decisions"] = []  # F0 son las decisiones: se listan en su sección
        elif ev and n == len(ev):
            if not not_validated and not pending:
                state = "hecho"
                p["note"] = f"{n} de {len(ev)} salidas en disco; controles validados"
            else:
                state = "parcial"
                parts = []
                if missing_ctl:
                    parts.append("faltan " + ", ".join(missing_ctl))
                elif not_validated:
                    parts.append(f"{len(not_validated)} pasos sin control validado")
                if pending:
                    parts.append(f"{len(pending)} decisiones pendientes")
                p["note"] = "Salidas en disco; " + "; ".join(parts)
        elif n:
            state = "en curso"
            p["note"] = f"{n} de {len(ev)} salidas en disco"
        elif pending:
            state = "decision"
            p["note"] = f"sin salidas; {len(pending)} decisiones pendientes la afectan"
        else:
            state = "planificado"
            p["note"] = "sin salidas todavía"
        p["missing"] = ([{"kind": "control", "node": c["node"], "text": m["text"], "short": m["short"]}
                         for c in controls for m in c["missing"]]
                        + [{"kind": "archivo", "text": e["path"], "short": e["path"]} for e in ev if not e["exists"]])
        p["state"] = phase_state(state)
    return {"available": True, "diagram": code["text"] if code else None, "phases": found, "source": _src("plan_ipa", "fases")}


def plan() -> dict:
    from api.pipeline_info import load_pipeline, migracion_sections

    risks = docs.section("plan_ipa", "riesgos")
    risks_d = docs.section("plan_datos", "riesgos")
    checked = docs.section("plan_ipa", "comprobado")
    p = load_pipeline()
    return {
        "intro": docs.doc_intro("plan_ipa"),
        "phases": phases(),
        "decisions": decisions(),
        "risks": [{"source": _src("plan_ipa", "riesgos"), "blocks": risks["blocks"]} if risks else None,
                  {"source": _src("plan_datos", "riesgos"), "blocks": risks_d["blocks"]} if risks_d else None],
        "checked": {"source": _src("plan_ipa", "comprobado"), "blocks": checked["blocks"]} if checked else None,
        "missing_controls": p.get("missing_controls", []),
        "migracion": migracion_sections(),
        "preregistro": preregistro(),
    }


def preregistro() -> dict:
    if not PREREGISTRO.exists():
        return {"exists": False, "path": _rel(PREREGISTRO)}
    return {"exists": True, "path": _rel(PREREGISTRO), "title": docs.doc_title("preregistro"),
            "sections": docs.all_sections("preregistro")}


# ---------------------------------------------------------------------------
# Datos: plan, piloto de Piper, vocabulario, opacidad, voces
# ---------------------------------------------------------------------------


def data_plan() -> dict:
    out = {}
    for key in ("resumen", "grafemas", "audio", "transcripcion", "pseudopalabras", "decisiones"):
        s = docs.section("plan_datos", key)
        out[key] = s
    out["intro"] = docs.doc_intro("plan_datos")
    # Decisión de la fuente de audio (PLAN_IPA §1) para mostrarla arriba de la página de audio
    out["audio_decision"] = next((d for d in decisions()["items"] if "Piper" in d["text"] and d["state"] == "hecho"), None)
    return out


PILOT_LABELS = {
    "voz": "Voz", "voice": "Voz", "fricativa_sorda_zcr>vocal": "Fricativa sorda con más cruces por cero que las vocales",
    "oclusiva_rms<vocal": "Oclusiva con menos energía que las vocales", "dur_min_ms": "Duración mínima (ms)",
    "dur_mediana_ms": "Duración mediana (ms)", "n": "Límites", "sesgo_ms": "Sesgo mediano (ms)",
    "error_abs_mediano_ms": "Error absoluto mediano (ms)", "dentro_20ms": "≤ 20 ms", "dentro_40ms": "≤ 40 ms",
}


def _read_csv(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return None
    return {"path": _rel(path), "columns": rows[0], "labels": [PILOT_LABELS.get(c, c) for c in rows[0]], "rows": rows[1:]}


def _wav_parts(name: str) -> tuple[str, str, str] | None:
    m = re.match(r"^([a-z]{2})_(.+?)_(espeak|[a-z]{2}_[A-Z]{2}-.+)\.wav$", name)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def pilot() -> dict:
    sec = docs.section("plan_datos", "piloto")
    if not PILOT.exists():
        return {"exists": False, "doc": sec}
    words: dict[tuple[str, str], dict] = {}
    for f in sorted((PILOT / "wav").glob("*.wav")) if (PILOT / "wav").exists() else []:
        parts = _wav_parts(f.name)
        if not parts:
            continue
        lang, word, voice = parts
        # "<palabra>_raw": la misma palabra sintetizada desde la IPA sin normalizar
        label = word[:-4] + " (IPA sin normalizar)" if word.endswith("_raw") else word
        w = words.setdefault((lang, word), {"lang": lang, "word": word, "label": label, "phonemes": None, "files": []})
        w["files"].append({"voice": voice, "name": f.name})
    seg = PILOT / "segments.json"
    if seg.exists():
        try:
            for s in json.loads(seg.read_text(encoding="utf-8")):
                if s.get("source") == "espeak":
                    w = words.get((s.get("lang"), s.get("word")))
                    if w is not None:
                        w["phonemes"] = (w["phonemes"] or []) + [s.get("phoneme")]
        except (ValueError, TypeError):
            pass
    order = {c: i for i, c in enumerate(LANGUAGE_ORDER)}
    return {
        "exists": True,
        "dir": _rel(PILOT),
        "doc": sec,
        "checks": _read_csv(PILOT / "checks.csv"),
        "boundaries": _read_csv(PILOT / "boundary_summary.csv"),
        "spectrograms": (PILOT / "spectrograms.png").exists(),
        "words": sorted(words.values(), key=lambda w: (order.get(w["lang"], 9), w["word"])),
    }


def pilot_file(name: str) -> Path:
    """Archivo del piloto por nombre (sin rutas): el png de espectrogramas, un csv o un wav."""
    if "/" in name or "\\" in name or name.startswith("."):
        raise KeyError(name)
    if name.endswith(".wav"):
        path = PILOT / "wav" / name
    elif name in ("spectrograms.png", "checks.csv", "boundary_summary.csv", "boundary_errors.csv"):
        path = PILOT / name
    else:
        raise KeyError(name)
    if not path.is_file():
        raise KeyError(name)
    return path


# --- vocabulario equiparado ---------------------------------------------------

VOCAB_NUMERIC = ("n_letters", "n_phonemes", "zipf")


def _read_tsv(path: Path) -> list[dict]:
    # csv con todo como texto: nada de convertir "01" en 1
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _stats(vals: list[float]) -> dict:
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "sd": None}
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else None
    return {"n": len(vals), "mean": m, "sd": sd}


def lexicon() -> dict:
    """Resumen del vocabulario equiparado por idioma (data/lexicon/<lang>/vocab.tsv), si existe."""
    langs = {}
    for lang in LANGUAGE_ORDER:
        path = LEXICON / lang / "vocab.tsv"
        if not path.exists():
            langs[lang] = {"exists": False, "path": _rel(path)}
            continue
        rows = _read_tsv(path)
        splits: dict[str, int] = {}
        for r in rows:
            splits[r.get("split") or "—"] = splits.get(r.get("split") or "—", 0) + 1
        langs[lang] = {"exists": True, "path": _rel(path), "n": len(rows), "splits": splits,
                       "stats": {k: _stats([_num(r.get(k)) for r in rows]) for k in VOCAB_NUMERIC}}
    # Diferencia estandarizada (SMD) máxima entre pares de idiomas, por variable (control de PLAN_IPA §5)
    smd = {}
    present = [l for l in LANGUAGE_ORDER if langs[l].get("exists")]
    for k in VOCAB_NUMERIC:
        best = None
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                sa, sb = langs[a]["stats"][k], langs[b]["stats"][k]
                if sa["sd"] is None or sb["sd"] is None:
                    continue
                pooled = math.sqrt((sa["sd"] ** 2 + sb["sd"] ** 2) / 2)
                if pooled > 0:
                    d = abs(sa["mean"] - sb["mean"]) / pooled
                    if best is None or d > best["smd"]:
                        best = {"smd": d, "pair": [a, b]}
        smd[k] = best
    return {"langs": langs, "max_smd": smd, "columns": ["word_id", "word", "phonemes", "n_letters", "n_phonemes", "zipf", "split"]}


def vocab(lang: str, split: str | None = None, limit: int = 500) -> dict:
    path = LEXICON / lang / "vocab.tsv"
    if lang not in LANGUAGE_ORDER or not path.exists():
        raise KeyError(lang)
    rows = _read_tsv(path)
    if split:
        rows = [r for r in rows if r.get("split") == split]
    return {"lang": lang, "path": _rel(path), "total": len(rows), "rows": rows[:limit]}


# --- opacidad medida ----------------------------------------------------------


def _vc(x) -> dict | None:
    """Normaliza {value, ci} desde un número, {value, ci} o {type: {...}, token: {...}}."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return {"value": float(x), "ci": None}
    if isinstance(x, dict):
        if "value" in x:
            ci = x.get("ci")
            return {"value": _num(x["value"]), "ci": ci if isinstance(ci, list) and len(ci) == 2 else None}
        if "type" in x:
            return _vc(x["type"])
    return None


def opacity() -> dict:
    """experiments/opacity/opacity.json, si existe, con un resumen por idioma."""
    if not OPACITY_JSON.exists():
        return {"exists": False, "path": _rel(OPACITY_JSON), "preregistro": preregistro(), "definition": _opacity_definition()}
    try:
        raw = json.loads(OPACITY_JSON.read_text(encoding="utf-8"))
    except ValueError as exc:
        return {"exists": True, "error": f"No se pudo leer {_rel(OPACITY_JSON)}: {exc}", "path": _rel(OPACITY_JSON)}
    langs = raw.get("langs", {}) if isinstance(raw, dict) else {}
    summary = []
    for lang in LANGUAGE_ORDER:
        d = langs.get(lang)
        if not isinstance(d, dict):
            continue
        hpg = d.get("H_PG")
        summary.append({
            "lang": lang,
            "H_PG_type": _vc(hpg.get("type") if isinstance(hpg, dict) and "type" in hpg else hpg),
            "H_PG_token": _vc(hpg.get("token")) if isinstance(hpg, dict) else None,
            "H_GP": _vc(d.get("H_GP")),
            "H_PG_ctx1": _vc(d.get("H_PG_ctx1")),
            "bayes_ceiling": _vc(d.get("bayes_ceiling")),
            "complexity": d.get("complexity") if isinstance(d.get("complexity"), dict) else None,
            "n_letters": len(d.get("per_letter") or []),
        })
    meta = {k: v for k, v in raw.items() if k != "langs"} if isinstance(raw, dict) else {}
    return {"exists": True, "path": _rel(OPACITY_JSON), "summary": summary, "meta": meta,
            "preregistro": preregistro(), "definition": _opacity_definition()}


def opacity_letters(lang: str) -> dict:
    if not OPACITY_JSON.exists():
        raise KeyError("opacity")
    raw = json.loads(OPACITY_JSON.read_text(encoding="utf-8"))
    d = (raw.get("langs") or {}).get(lang)
    if not isinstance(d, dict):
        raise KeyError(lang)
    per = d.get("per_letter") or []
    if isinstance(per, dict):  # {letra: {...}}
        per = [{"letter": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in per.items()]
    def show(v):
        # listas de {phoneme, p} y conteos {fonema: n} como texto corto para la tabla
        if isinstance(v, list) and all(isinstance(x, dict) for x in v):
            return ", ".join(f"{x.get('phoneme', '?')} {x.get('p', 0):.2f}" if isinstance(x.get("p"), (int, float)) else str(x) for x in v)
        if isinstance(v, dict):
            return ", ".join(f"{k}:{n}" for k, n in v.items())
        return v

    per = [{k: show(v) for k, v in r.items()} for r in per if isinstance(r, dict)]
    cols: list[str] = []
    for r in per:
        for k in r:
            if k not in cols:
                cols.append(k)
    return {"lang": lang, "columns": cols, "rows": per, "path": _rel(OPACITY_JSON)}


# --- audio Piper y calidad de voces --------------------------------------------


def voices() -> dict:
    index = []
    for lang in LANGUAGE_ORDER:
        for kind in ("words", "pseudowords", "phonemes"):
            path = AUDIOS / lang / kind / "index.tsv"
            entry = {"lang": lang, "kind": kind, "path": _rel(path), "exists": path.exists()}
            if path.exists():
                rows = _read_tsv(path)
                entry["rows"] = len(rows)
                entry["columns"] = list(rows[0].keys()) if rows else []
                for col in ("voice", "voz", "speaker"):
                    if rows and col in rows[0]:
                        entry["voices"] = sorted({r[col] for r in rows if r.get(col)})
                        break
            index.append(entry)
    quality = None
    if VOICES_JSON.exists():
        try:
            q = json.loads(VOICES_JSON.read_text(encoding="utf-8"))
            voces = q.get("voces") if isinstance(q, dict) else None
            quality = {
                "meta": {k: q.get(k) for k in ("fecha", "commit", "script", "genero", "nota_snr", "umbrales", "resumen") if isinstance(q, dict) and k in q},
                "voices": [{"voice_id": v.get("voice_id"), "lang": v.get("lang"), "speaker": v.get("speaker_name"), "gender": v.get("gender_f0"),
                            "pass": v.get("pass"), "reasons": v.get("reasons") or [], "metrics": v.get("metrics") or {}}
                           for v in (voces or []) if isinstance(v, dict)],
            }
        except (ValueError, AttributeError) as exc:
            quality = {"error": str(exc)}
    registry = None
    if VOICE_REGISTRY.exists():
        try:
            r = json.loads(VOICE_REGISTRY.read_text(encoding="utf-8"))
            registry = {k: r.get(k) for k in ("fecha", "generado_por", "plan", "estado", "voices", "genero_por_idioma_f0") if k in r}
        except ValueError as exc:
            registry = {"error": str(exc)}
    return {"index": index, "quality": quality, "quality_path": _rel(VOICES_JSON), "quality_exists": VOICES_JSON.exists(),
            "registry": registry, "registry_path": _rel(VOICE_REGISTRY), "registry_exists": VOICE_REGISTRY.exists()}


def opacity_values() -> dict | None:
    """H(P|G) por tipo, por idioma, para la tabla de transparencia."""
    o = opacity()
    if not o.get("exists") or not o.get("summary"):
        return None
    return {s["lang"]: s["H_PG_type"] for s in o["summary"] if s.get("H_PG_type")}
