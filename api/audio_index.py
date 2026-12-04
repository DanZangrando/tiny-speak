"""Índices de audio grandes (data/audios/<lang>/<tipo>/index.tsv) para escuchar, sin cargarlos en memoria.

Los índices de MSWC tienen cientos de miles de filas (el de fonemas del inglés pesa ~240 MB).
Se recorren una vez para un resumen (filas por rol, voces o cantidad de hablantes, unidades) y
la posición en bytes de la primera fila de cada unidad; después cada pedido lee sólo lo que
necesita. El resumen se recalcula si cambia el archivo.

Los cortes de fonema de MSWC no son archivos: son tramos [start_ms, end_ms] del clip de la
palabra (columna `file` = ../mswc_words/…). Se recortan como en el entrenamiento
(training.piper_dataset.slice_cut: ±20 ms de margen y mínimo 60 ms).
"""
from __future__ import annotations

import io
import json
import threading
from collections import Counter, defaultdict
from pathlib import Path

from api.states import LANGUAGE_ORDER

KINDS = ("words", "pseudowords", "phonemes", "pool_words", "phonemes_pool", "mswc_words", "mswc_phonemes")
KIND_LABELS = {
    "words": "Palabras · Piper", "pseudowords": "Pseudopalabras · Piper", "phonemes": "Fonemas · cortes de Piper",
    "pool_words": "Palabras del pool · Piper", "phonemes_pool": "Fonemas del pool · Piper",
    "mswc_words": "Palabras · MSWC", "mswc_phonemes": "Fonemas · cortes de MSWC",
}
SLICED = {"mswc_phonemes"}  # el archivo es el clip entero: se recorta con start_ms/end_ms
CUT_MARGIN_MS, CUT_MIN_MS = 20.0, 60.0  # los de training/piper_dataset.py (respaldo si no se puede importar)

_lock = threading.Lock()
_cache: dict[str, tuple[float, dict]] = {}


def _audios() -> Path:
    from api import lexicon

    return lexicon.AUDIOS  # una sola raíz (los tests la cambian en api.lexicon)


def index_path(lang: str, kind: str) -> Path:
    if lang not in LANGUAGE_ORDER or kind not in KINDS:
        raise KeyError(f"{lang}/{kind}")
    return _audios() / lang / kind / "index.tsv"


def _unquote(s: str) -> str:
    return s[1:-1].replace('""', '"') if len(s) >= 2 and s[0] == s[-1] == '"' else s


def _row(cols: list[str], header: list[str]) -> dict:
    r = dict(zip(header, cols))
    try:
        params = json.loads(_unquote(r.get("params") or "") or "{}")
    except ValueError:
        params = {}

    def num(k):
        try:
            return float(r[k]) if r.get(k) else None
        except ValueError:
            return None

    return {"sample_id": r.get("sample_id"), "unit_id": r.get("unit_id"), "label": r.get("label"),
            "voice_id": r.get("voice_id"), "speaker": r.get("speaker") or None, "voice_role": r.get("voice_role"),
            "split": r.get("split"), "dur_ms": num("dur_ms"), "start_ms": num("start_ms"), "end_ms": num("end_ms"),
            "file": r.get("file"), "source_sample": r.get("source_sample") or None, "params": params}


def summary(lang: str, kind: str) -> dict:
    """Filas, roles, voces (Piper) o hablantes (MSWC) y unidades con su cantidad. Cacheado por mtime."""
    path = index_path(lang, kind)
    if not path.exists():
        return {"lang": lang, "kind": kind, "exists": False, "path": f"data/audios/{lang}/{kind}/index.tsv"}
    mtime = path.stat().st_mtime
    key = str(path)
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == mtime:
            return hit[1]
    roles, splits = Counter(), Counter()
    voices: dict[str, Counter] = defaultdict(Counter)
    speakers: dict[str, set] = defaultdict(set)
    units: dict[str, dict] = {}
    offsets: dict[str, int] = {}
    n = 0
    with path.open("rb") as fh:
        header = fh.readline().decode("utf-8").rstrip("\n").split("\t")
        ix = {c: i for i, c in enumerate(header)}
        pos = fh.tell()
        for raw in fh:
            cols = raw.decode("utf-8").rstrip("\n").split("\t")
            if len(cols) < len(header):
                pos += len(raw)
                continue
            n += 1
            role, unit, voice = cols[ix["voice_role"]], cols[ix["unit_id"]], cols[ix["voice_id"]]
            roles[role] += 1
            splits[cols[ix["split"]]] += 1
            if voice.startswith("mswc:"):
                speakers[role].add(voice)
            else:
                voices[voice][role] += 1
            u = units.get(unit)
            if u is None:
                units[unit] = {"unit_id": unit, "label": cols[ix["label"]], "n": 1}
                offsets[unit] = pos
            else:
                u["n"] += 1
            pos += len(raw)
    out = {
        "lang": lang, "kind": kind, "label": KIND_LABELS[kind], "exists": True, "path": f"data/audios/{lang}/{kind}/index.tsv",
        "rows": n, "roles": dict(roles), "splits": dict(splits),
        "voices": [{"voice_id": v, "roles": dict(c), "n": sum(c.values())} for v, c in sorted(voices.items())],
        "speakers": {r: len(s) for r, s in speakers.items()},
        "units": sorted(units.values(), key=lambda u: u["unit_id"]),
        "sliced": kind in SLICED, "_offsets": offsets, "_header": header,
    }
    with _lock:
        _cache[key] = (mtime, out)
    return out


def public_summary(lang: str, kind: str) -> dict:
    s = summary(lang, kind)
    return {k: v for k, v in s.items() if not k.startswith("_")}


def browse(lang: str, kind: str, role: str | None = None, voice: str | None = None, unit: str | None = None,
           per_unit: int = 2, limit: int = 40) -> dict:
    """Muestras para escuchar: a lo sumo `per_unit` por unidad, filtradas por rol, voz y unidad."""
    s = summary(lang, kind)
    if not s.get("exists"):
        return {**{k: v for k, v in s.items() if not k.startswith("_")}, "samples": []}
    path = index_path(lang, kind)
    header = s["_header"]
    ix = {c: i for i, c in enumerate(header)}
    start = s["_offsets"].get(unit, None) if unit else 0
    if unit and start is None:
        return {"lang": lang, "kind": kind, "samples": [], "total_unit": 0}
    picked: list[dict] = []
    per: Counter = Counter()
    if unit:
        per_unit = limit  # una sola unidad: todas sus muestras hasta el límite
    with path.open("rb") as fh:
        fh.seek(start or 0)
        if not start:
            fh.readline()  # encabezado
        for raw in fh:
            cols = raw.decode("utf-8").rstrip("\n").split("\t")
            if len(cols) < len(header):
                continue
            u = cols[ix["unit_id"]]
            if unit and u != unit:
                if per[unit]:
                    break  # el índice está agrupado por unidad: ya pasó
                continue
            if role and cols[ix["voice_role"]] != role:
                continue
            if voice and cols[ix["voice_id"]] != voice:
                continue
            if per[u] >= per_unit:
                continue
            per[u] += 1
            picked.append(_row(cols, header))
            if len(picked) >= limit:
                break
    return {"lang": lang, "kind": kind, "label": KIND_LABELS[kind], "sliced": kind in SLICED, "samples": picked,
            "path": s["path"]}


def find(lang: str, kind: str, sample_id: str) -> dict:
    s = summary(lang, kind)
    if not s.get("exists"):
        raise KeyError(sample_id)
    unit = sample_id.split("/", 1)[0]
    start = s["_offsets"].get(unit)
    if start is None:
        raise KeyError(sample_id)
    header = s["_header"]
    with index_path(lang, kind).open("rb") as fh:
        fh.seek(start)
        for raw in fh:
            cols = raw.decode("utf-8").rstrip("\n").split("\t")
            if cols and cols[0] == sample_id:
                return _row(cols, header)
    raise KeyError(sample_id)


def file_of(lang: str, kind: str, row: dict) -> Path:
    """Archivo de audio de una fila, siempre dentro de data/audios/<lang>/."""
    base = (_audios() / lang).resolve()
    path = (_audios() / lang / kind / (row.get("file") or "")).resolve()
    if path.suffix != ".wav" or not path.is_relative_to(base) or not path.is_file():
        raise KeyError(row.get("file"))
    return path


def _slice(audio, sr: int, start_ms: float, end_ms: float):
    try:
        from training.piper_dataset import slice_cut

        return slice_cut(audio, sr, start_ms, end_ms)
    except ImportError:  # el mismo margen y mínimo que el entrenamiento
        import numpy as np

        m = CUT_MARGIN_MS / 1000 * sr
        a, b = max(0, int(round(start_ms / 1000 * sr - m))), min(len(audio), int(round(end_ms / 1000 * sr + m)))
        seg = audio[a:b]
        short = int(round(CUT_MIN_MS / 1000 * sr)) - len(seg)
        return np.pad(seg, (short // 2, short - short // 2)) if short > 0 else seg


def wav_bytes(lang: str, kind: str, sample_id: str) -> tuple[bytes, dict, list[tuple[float, float, str]] | None]:
    """WAV de una muestra: el archivo tal cual o, en los cortes de MSWC, el tramo recortado.

    Devuelve (bytes, fila del índice, marcas): en un corte de MSWC, la marca es el tramo del
    fonema dentro del recorte (sin el margen ni el relleno), para dibujarla en el espectrograma.
    """
    import soundfile as sf

    row = find(lang, kind, sample_id)
    path = file_of(lang, kind, row)
    if kind not in SLICED:
        return path.read_bytes(), row, None
    if row["start_ms"] is None or row["end_ms"] is None:
        raise KeyError(sample_id)
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    seg = _slice(audio, sr, row["start_ms"], row["end_ms"])
    # dónde quedó el fonema dentro del recorte (mismo cálculo que slice_cut)
    a = max(0, int(round(row["start_ms"] / 1000 * sr - CUT_MARGIN_MS / 1000 * sr)))
    b = min(len(audio), int(round(row["end_ms"] / 1000 * sr + CUT_MARGIN_MS / 1000 * sr)))
    pad_left = max(0, len(seg) - (b - a)) // 2
    t0 = (row["start_ms"] / 1000 * sr - a + pad_left) / sr * 1000
    marks = [(t0, t0 + row["end_ms"] - row["start_ms"], row.get("label") or "")]
    buf = io.BytesIO()
    sf.write(buf, seg, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), row, marks
