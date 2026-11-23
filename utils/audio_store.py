"""utils/audio_store.py — Audio por idioma y tipo de unidad, con índice y procedencia (F2).

Layout (arregla el bug 8: los idiomas no se mezclan en disco):

    <root>/<lang>/<kind>/<unit_id>/<sample>.wav
    <root>/<lang>/<kind>/index.tsv
    <root>/<lang>/<kind>/provenance.json

con `kind` ∈ {words, pseudowords, phonemes} y `root` = data/audios por defecto.
`unit_id` es ASCII: el `word_id`/`pseudo_id` de F1 o el id de fonema (`phoneme_unit_id`,
o el de `data/lexicon/<lang>/units.json` si F1 lo define).

Columnas de index.tsv (una fila por muestra):
    sample_id, unit_id, label, voice, speaker, split, voice_role, params (JSON),
    start_ms, end_ms (corte en el audio fuente; vacíos si no es fonema),
    source_sample (muestra de palabra de la que sale el corte), sr, dur_ms, file (relativo a <lang>/<kind>).

`clear(lang, kind)` borra sólo `<lang>/<kind>`, nunca todo el árbol.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = ROOT / "data" / "audios"
KINDS = ("words", "pseudowords", "phonemes")
LANGS = ("es", "fr", "en")
COLUMNS = ["sample_id", "unit_id", "label", "voice", "speaker", "split", "voice_role", "params",
           "start_ms", "end_ms", "source_sample", "sr", "dur_ms", "file"]
_ASCII_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def phoneme_unit_id(ph: str, mapping: Optional[dict] = None) -> str:
    """Id ASCII de un fonema: el de `mapping` si está; si no, `ph_` + puntos de código en hex
    (p. ej. tʃ → ph_0074-0283). "sil" → "sil"."""
    if mapping and ph in mapping:
        return mapping[ph]
    if ph == "sil":
        return "sil"
    return "ph_" + "-".join(f"{ord(c):04x}" for c in ph)


def check_id(s: str, what: str = "id") -> str:
    if not _ASCII_ID.match(s or ""):
        raise ValueError(f"{what} no ASCII o vacío: {s!r}")
    return s


def kind_dir(root: Path | str, lang: str, kind: str) -> Path:
    if lang not in LANGS:
        raise ValueError(f"idioma desconocido: {lang}")
    if kind not in KINDS:
        raise ValueError(f"tipo desconocido: {kind}")
    return Path(root) / lang / kind


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(np.asarray(audio, np.float32), -1, 1), sr, subtype="PCM_16")


def read_index(root: Path | str, lang: str, kind: str) -> list[dict]:
    p = kind_dir(root, lang, kind) / "index.tsv"
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class AudioStore:
    """Escribe muestras de un idioma y un tipo, y mantiene index.tsv.

    Uso:
        with AudioStore(root, "es", "words") as st:
            st.add(unit_id, sample, audio, sr, voice=..., ...)
        st.write_provenance({...})
    Una muestra con el mismo sample_id reemplaza a la anterior.
    """

    def __init__(self, root: Path | str, lang: str, kind: str):
        self.root, self.lang, self.kind = Path(root), lang, kind
        self.dir = kind_dir(root, lang, kind)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, dict] = {r["sample_id"]: r for r in read_index(root, lang, kind)}

    def add(self, unit_id: str, sample: str, audio: np.ndarray, sr: int, *, label: str = "",
            voice: str = "", speaker: Optional[object] = None, split: str = "", voice_role: str = "",
            params: Optional[dict] = None, start_ms: Optional[float] = None, end_ms: Optional[float] = None,
            source_sample: str = "") -> dict:
        check_id(unit_id, "unit_id")
        check_id(sample, "sample")
        rel = f"{unit_id}/{sample}.wav"
        write_wav(self.dir / rel, audio, sr)
        row = {
            "sample_id": f"{unit_id}/{sample}", "unit_id": unit_id, "label": label, "voice": voice,
            "speaker": "" if speaker is None else str(speaker), "split": split, "voice_role": voice_role,
            "params": json.dumps(params or {}, sort_keys=True, ensure_ascii=False),
            "start_ms": "" if start_ms is None else f"{start_ms:.2f}",
            "end_ms": "" if end_ms is None else f"{end_ms:.2f}",
            "source_sample": source_sample, "sr": str(sr),
            "dur_ms": f"{len(audio) / sr * 1000:.2f}", "file": rel,
        }
        self.rows[row["sample_id"]] = row
        return row

    def save_index(self) -> Path:
        p = self.dir / "index.tsv"
        tmp = p.with_suffix(".tsv.tmp")
        with open(tmp, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
            w.writeheader()
            for k in sorted(self.rows):
                w.writerow({c: self.rows[k].get(c, "") for c in COLUMNS})
        tmp.replace(p)
        return p

    def write_provenance(self, prov: dict) -> Path:
        p = self.dir / "provenance.json"
        p.write_text(json.dumps({"lang": self.lang, "kind": self.kind, "n_samples": len(self.rows), **prov},
                                ensure_ascii=False, indent=1, default=str))
        return p

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.save_index()
        return False


def list_samples(root: Path | str, lang: str, kind: str, split: Optional[str] = None,
                 voice: Optional[str] = None, voice_role: Optional[str] = None,
                 unit_id: Optional[str] = None) -> list[dict]:
    """Filas del índice filtradas; cada una con `path` absoluto al wav."""
    d = kind_dir(root, lang, kind)
    out = []
    for r in read_index(root, lang, kind):
        if split is not None and r["split"] != split:
            continue
        if voice is not None and r["voice"] != voice:
            continue
        if voice_role is not None and r["voice_role"] != voice_role:
            continue
        if unit_id is not None and r["unit_id"] != unit_id:
            continue
        out.append({**r, "path": str(d / r["file"])})
    return out


def units(root: Path | str, lang: str, kind: str) -> list[str]:
    return sorted({r["unit_id"] for r in read_index(root, lang, kind)})


def clear(root: Path | str, lang: str, kind: str) -> None:
    """Borra sólo <root>/<lang>/<kind>."""
    d = kind_dir(root, lang, kind)
    if d.exists():
        shutil.rmtree(d)


def iter_langs(root: Path | str) -> Iterable[str]:
    return [l for l in LANGS if (Path(root) / l).is_dir()]
