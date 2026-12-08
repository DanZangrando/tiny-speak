"""Diccionario por idioma y audio de Piper (F1 + F2), para escuchar y discutir los datos.

Lee lo que escriben scripts/build_lexicon.py (data/lexicon/<lang>/) y
scripts/generate_audio_piper.py (data/audios/<lang>/{words,pseudowords,phonemes}/index.tsv).
Los índices de fonemas tienen ~100 mil filas: se leen una vez y se recargan si cambia el archivo.
"""
from __future__ import annotations

import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from api.paths import REPO
from api.states import LANGUAGE_ORDER

LEXICON = REPO / "data" / "lexicon"
AUDIOS = REPO / "data" / "audios"
VOICE_REGISTRY = REPO / "data" / "voices" / "registry.json"
# Tipos de audio por idioma (data/audios/<lang>/<tipo>/): Piper y MSWC. La lista vive en api/audio_index.py.
from api.audio_index import KINDS, SLICED  # noqa: E402
# Tipo de entrada del diccionario → carpeta de su audio y de sus cortes. «pool» son las palabras del
# pool fuera del vocabulario que refuerzan las clases chicas, sólo para el juez de fonemas
# (scripts/augment_rare_phonemes.py).
AUDIO_KIND = {"words": "words", "pseudowords": "pseudowords", "pool": "pool_words"}
CUT_KIND = {"words": "phonemes", "pool": "phonemes_pool"}
# Parámetros de síntesis que se muestran por muestra (el resto queda en el índice)
SYNTH_PARAMS = ("length_scale", "noise_scale", "noise_w_scale", "stress_source", "class", "position",
                "core_start_ms", "core_end_ms")

_cache: dict[tuple, tuple[float, object]] = {}


def _cached(path: Path, build):
    """Resultado de build(path), recalculado sólo si cambia el mtime del archivo."""
    key = (str(path), build.__name__)
    mtime = path.stat().st_mtime
    hit = _cache.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    val = build(path)
    _cache[key] = (mtime, val)
    return val


def _read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _check_lang(lang: str) -> None:
    if lang not in LANGUAGE_ORDER:
        raise KeyError(lang)


def _fold(s: str) -> str:
    """Minúsculas sin diacríticos, para buscar 'nino' y encontrar 'niño'."""
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c))


def _parse_alignment(s: str) -> list[list[str]]:
    """'t:ð|h:ε|e:ə' → [['t','ð'], ['h','ε'], ['e','ə']]."""
    out = []
    for part in (s or "").split("|"):
        if ":" in part:
            letter, chunk = part.split(":", 1)
            out.append([letter, chunk])
    return out


# --- léxico ---------------------------------------------------------------------


def _load_words(path: Path) -> list[dict]:
    lang_dir = path.parent
    align = {r["word"]: r for r in _read_tsv(lang_dir / "align.tsv")} if (lang_dir / "align.tsv").exists() else {}
    rows = []
    for r in _read_tsv(path):
        a = align.get(r["word"], {})
        rows.append({"id": r["word_id"], "spelling": r["word"], "phonemes": r["phonemes"], "split": r["split"],
                     "zipf": float(r["zipf"]), "n_letters": int(r["n_letters"]), "n_phonemes": int(r["n_phonemes"]),
                     "alignment": _parse_alignment(a.get("alignment", ""))})
    return rows


def _load_pseudo(path: Path) -> list[dict]:
    return [{"id": r["pseudo_id"], "spelling": r["spelling"], "phonemes": r["phonemes"], "split": "pseudo",
             "n_letters": int(r["n_letters"]), "n_phonemes": int(r["n_phonemes"]),
             "rule_consistent": r.get("rule_consistent") == "1", "spelling_source": r.get("spelling_source"),
             "stress_source": r.get("stress_source"), "alignment": []}
            for r in _read_tsv(path)]


def _load_pool(path: Path) -> list[dict]:
    rows = _load_words(path)
    targets = {r["word_id"]: r.get("targets", "") for r in _read_tsv(path)}
    return [{**r, "targets": [t for t in targets.get(r["id"], "").split(",") if t]} for r in rows]


def _entries(lang: str, kind: str) -> list[dict]:
    _check_lang(lang)
    if kind == "words":
        path = LEXICON / lang / "vocab.tsv"
        return _cached(path, _load_words) if path.exists() else []
    if kind == "pseudowords":
        path = LEXICON / lang / "pseudowords.tsv"
        return _cached(path, _load_pseudo) if path.exists() else []
    if kind == "pool":
        path = LEXICON / lang / "pool_extra.tsv"
        return _cached(path, _load_pool) if path.exists() else []
    raise KeyError(kind)


# --- índices de audio -----------------------------------------------------------


def _load_index(path: Path) -> list[dict]:
    rows = []
    for r in _read_tsv(path):
        try:
            params = json.loads(r.get("params") or "{}")
        except ValueError:
            params = {}
        rows.append({"sample_id": r["sample_id"], "unit_id": r["unit_id"], "label": r["label"], "voice_id": r["voice_id"],
                     "voice_role": r["voice_role"], "split": r["split"], "dur_ms": float(r["dur_ms"] or 0),
                     "file": r["file"], "source_sample": r.get("source_sample") or "",
                     "start_ms": float(r["start_ms"]) if r.get("start_ms") else None,
                     "end_ms": float(r["end_ms"]) if r.get("end_ms") else None,
                     "params": {k: params[k] for k in SYNTH_PARAMS if k in params}})
    return rows


def _index(lang: str, kind: str) -> list[dict]:
    _check_lang(lang)
    if kind not in KINDS:
        raise KeyError(kind)
    path = AUDIOS / lang / kind / "index.tsv"
    return _cached(path, _load_index) if path.exists() else []


def _group_by(path: Path, field: str):
    def build(p: Path) -> dict:
        out = defaultdict(list)
        for r in _load_index(p):
            out[r[field]].append(r)
        return dict(out)
    build.__name__ = f"by_{field}"
    return _cached(path, build)


def _by_unit(lang: str, kind: str) -> dict[str, list[dict]]:
    path = AUDIOS / lang / kind / "index.tsv"
    return _group_by(path, "unit_id") if path.exists() else {}


def _cuts_by_word(lang: str, cut_kind: str = "phonemes") -> dict[str, list[dict]]:
    """Cortes de fonema agrupados por la palabra de la que salen (source_sample = w_0001/voz__v00)."""
    path = AUDIOS / lang / cut_kind / "index.tsv"
    if not path.exists():
        return {}

    def by_source_word(p: Path) -> dict:
        out = defaultdict(list)
        for r in _load_index(p):
            out[r["source_sample"].split("/", 1)[0]].append(r)
        return dict(out)
    return _cached(path, by_source_word)


def voices(lang: str) -> list[dict]:
    _check_lang(lang)
    if not VOICE_REGISTRY.exists():
        return []
    reg = json.loads(VOICE_REGISTRY.read_text(encoding="utf-8"))
    return [{k: v.get(k) for k in ("voice_id", "speaker_name", "gender", "gender_source", "role", "f0_median_hz", "model")}
            for v in reg.get("voices", []) if v.get("lang") == lang and v.get("enabled")]


def _sample_out(r: dict, lang: str, kind: str) -> dict:
    return {"sample_id": r["sample_id"], "voice_id": r["voice_id"], "voice_role": r["voice_role"], "label": r["label"],
            "dur_ms": round(r["dur_ms"], 1), "file": r["file"], "kind": kind, "lang": lang, "params": r["params"],
            "source_sample": r["source_sample"] or None, "start_ms": r["start_ms"], "end_ms": r["end_ms"]}


# --- API --------------------------------------------------------------------------


def dictionary(lang: str, kind: str = "words", q: str | None = None, split: str | None = None,
               phoneme: str | None = None, limit: int = 60, offset: int = 0) -> dict:
    """Entradas del diccionario con su alineación letra → fonemas y cuántos audios tienen."""
    rows = _entries(lang, kind)
    if q:
        fq = _fold(q.strip())
        rows = [r for r in rows if fq in _fold(r["spelling"]) or q.strip() in r["phonemes"].replace(" ", "")]
    if split:
        rows = [r for r in rows if r["split"] == split]
    if phoneme:
        rows = [r for r in rows if phoneme in r["phonemes"].split()]
    by_unit = _by_unit(lang, AUDIO_KIND[kind])
    page = [{**r, "n_audio": len(by_unit.get(r["id"], []))} for r in rows[offset:offset + limit]]
    splits = Counter(r["split"] for r in _entries(lang, kind))
    return {"lang": lang, "kind": kind, "total": len(rows), "offset": offset, "rows": page, "splits": dict(splits),
            "audio_exists": bool(by_unit), "voices": voices(lang)}


def entry(lang: str, kind: str, unit_id: str) -> dict:
    """Una palabra o pseudopalabra: todas sus muestras por voz y, si es palabra, sus cortes de fonema."""
    base = next((r for r in _entries(lang, kind) if r["id"] == unit_id), None)
    if base is None:
        raise KeyError(unit_id)
    samples = sorted(_by_unit(lang, AUDIO_KIND[kind]).get(unit_id, []), key=lambda r: r["sample_id"])
    by_voice: dict[str, list[dict]] = defaultdict(list)
    for r in samples:
        by_voice[r["voice_id"]].append(_sample_out(r, lang, AUDIO_KIND[kind]))
    cuts: dict[str, list[dict]] = defaultdict(list)
    if kind in CUT_KIND:
        for r in _cuts_by_word(lang, CUT_KIND[kind]).get(unit_id, []):
            cuts[r["source_sample"]].append(_sample_out(r, lang, CUT_KIND[kind]))
    for v in cuts.values():
        v.sort(key=lambda s: s["params"].get("position", 0))
    return {"lang": lang, "kind": kind, "entry": base, "voices": voices(lang),
            "samples": [{"voice_id": v, "samples": s} for v, s in by_voice.items()], "cuts": cuts}


def inventory(lang: str) -> dict:
    """Inventario de fonemas del idioma: conteos, clase acústica, cómo se escribe cada uno y cortes."""
    _check_lang(lang)
    units_path = LEXICON / lang / "units.json"
    if not units_path.exists():
        return {"lang": lang, "exists": False, "phonemes": []}
    units = json.loads(units_path.read_text(encoding="utf-8"))
    words = _entries(lang, "words")
    ipa = [p["ipa"] for p in units["phonemes"]]
    # Cómo se escribe cada fonema: el grafema (letras mudas unidas a su vecina: ch, ou, th) alineado
    # a un trozo que lo contiene, en el vocabulario.
    from utils.vocab_builder import grapheme_units

    spell: dict[str, Counter] = {p: Counter() for p in ipa}
    examples: dict[str, list[dict]] = {p: [] for p in ipa}
    for w in sorted(words, key=lambda r: -r["zipf"]):
        for graph, chunk in grapheme_units([(letter, tuple(_split_chunk(chunk))) for letter, chunk in w["alignment"]]):
            for p in chunk:
                if p in spell:
                    spell[p][graph] += 1
                    if len(examples[p]) < 8 and all(e["id"] != w["id"] for e in examples[p]):
                        examples[p].append({"id": w["id"], "spelling": w["spelling"], "phonemes": w["phonemes"],
                                            "grapheme": graph, "split": w["split"]})
    cuts, pool_cuts = _by_label(lang), _by_label(lang, "phonemes_pool")
    extra_path = LEXICON / lang / "pool_extra.json"
    extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.exists() else {}
    out = []
    for p in units["phonemes"]:
        c = cuts.get(p["ipa"], [])
        roles = Counter(r["voice_role"] for r in c)
        total = sum(spell[p["ipa"]].values())
        out.append({**p, "class": next((r["params"].get("class") for r in c + pool_cuts.get(p["ipa"], []) if r["params"].get("class")), None),
                    "n_cuts": len(c), "n_cuts_train_voices": roles.get("train", 0), "n_cuts_test_voices": roles.get("test", 0),
                    "n_cuts_pool": len(pool_cuts.get(p["ipa"], [])),
                    "n_pool_extra_tokens": extra.get("agregados", {}).get(p["ipa"], 0),
                    "spellings": [{"letters": k, "n": n, "p": n / total} for k, n in spell[p["ipa"]].most_common(6)] if total else [],
                    "examples": examples[p["ipa"]]})
    return {"lang": lang, "exists": True, "voice": units.get("voice"), "phonemes": out,
            "min_train_tokens": extra.get("min_tokens", 20),
            "pool_extra": {k: extra.get(k) for k in ("n_words", "no_llegan", "excluidas", "criterio", "uso")} if extra else None}


def _split_chunk(chunk: str) -> list[str]:
    """Trozo de alineación → fonemas: 'k+s' → ['k', 's']; 'ε' (letra muda) → []."""
    return [] if chunk in ("ε", "") else chunk.split("+")


def _by_label(lang: str, cut_kind: str = "phonemes") -> dict[str, list[dict]]:
    path = AUDIOS / lang / cut_kind / "index.tsv"
    return _group_by(path, "label") if path.exists() else {}


def phoneme_samples(lang: str, label: str, voice_id: str | None = None, per_voice: int = 4) -> dict:
    """Cortes de un fonema, unos pocos por voz y de palabras distintas, con su palabra de origen.
    Primero los de palabras del vocabulario; después los del pool extra (marcados `pool`)."""
    rows = [(r, "phonemes") for r in _by_label(lang).get(label, [])]
    rows += [(r, "phonemes_pool") for r in _by_label(lang, "phonemes_pool").get(label, [])]
    if voice_id:
        rows = [(r, k) for r, k in rows if r["voice_id"] == voice_id]
    words = {r["id"]: r for r in _entries(lang, "words") + _entries(lang, "pool")}
    picked: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, set] = defaultdict(set)
    for r, kind in rows:
        w = r["source_sample"].split("/", 1)[0]
        if len(picked[r["voice_id"]]) >= per_voice or w in seen[r["voice_id"]]:
            continue
        seen[r["voice_id"]].add(w)
        s = _sample_out(r, lang, kind)
        s["word"] = words.get(w, {}).get("spelling")
        s["word_id"] = w
        s["pool"] = kind == "phonemes_pool"
        picked[r["voice_id"]].append(s)
    return {"lang": lang, "label": label, "total": len(rows), "total_pool": sum(k == "phonemes_pool" for _, k in rows), "by_voice": [{"voice_id": v, "samples": s} for v, s in picked.items()]}


def audio_path(lang: str, kind: str, file: str) -> Path:
    """Archivo de audio entero; sólo dentro de data/audios/<lang>/<kind>/ y con extensión .wav.

    Los cortes de MSWC no son archivos sino tramos de un clip: se piden por sample_id
    (api/audio_index.wav_bytes), que los recorta como el entrenamiento."""
    _check_lang(lang)
    if kind not in KINDS or kind in SLICED:
        raise KeyError(kind)
    base = (AUDIOS / lang / kind).resolve()
    path = (base / file).resolve()
    if path.suffix != ".wav" or not path.is_relative_to(base) or not path.is_file():
        raise KeyError(file)
    return path


def word_marks(lang: str, kind: str, file: str) -> list[tuple[float, float, str]]:
    """Cortes de fonema (núcleo, sin el margen) de una muestra de palabra, para dibujarlos."""
    cut_kind = {"words": "phonemes", "pool_words": "phonemes_pool"}.get(kind)
    if cut_kind is None:
        return []
    source = file.removesuffix(".wav")
    cuts = [r for r in _cuts_by_word(lang, cut_kind).get(source.split("/", 1)[0], []) if r["source_sample"] == source]
    out = []
    for r in sorted(cuts, key=lambda r: r["params"].get("position", 0)):
        prm = r["params"]
        if r["label"] == "sil" or "core_start_ms" not in prm:
            continue
        out.append((prm["core_start_ms"], prm["core_end_ms"], r["label"]))
    return out


# --- reglas por letra (t_rules) -------------------------------------------------


def rules(lang: str, split: str | None = None, q: str | None = None, only_repair: bool = False,
          limit: int = 100, offset: int = 0) -> dict:
    """data/lexicon/<lang>/letter_rules.json: la regla de cada letra y, por palabra, la lectura
    por regla contra la pronunciación real (distancia de reparación)."""
    _check_lang(lang)
    import workspace

    path = workspace.rules_path(lang) if workspace.in_experiment() else LEXICON / lang / "letter_rules.json"
    if not path.exists():
        return {"lang": lang, "exists": False, "path": f"data/lexicon/{lang}/letter_rules.json"}
    raw = _cached(path, lambda p: json.loads(p.read_text(encoding="utf-8")))
    letters = [{"letter": k, **v} for k, v in sorted((raw.get("rules") or {}).items())]
    words = raw.get("words") or []
    if split:
        words = [w for w in words if w.get("split") == split]
    if q:
        fq = _fold(q.strip())
        words = [w for w in words if fq in _fold(w.get("word", ""))]
    if only_repair:
        words = [w for w in words if w.get("repair_distance")]
    return {"lang": lang, "exists": True, "path": f"data/lexicon/{lang}/letter_rules.json",
            "meta": {k: raw.get(k) for k in ("created", "script", "commit", "dirty", "params", "em_refit_vs_original")},
            "letters": letters, "letters_without_rule": raw.get("letters_without_rule") or [],
            "summary": raw.get("summary") or {}, "total": len(words), "offset": offset,
            "words": words[offset:offset + limit]}
