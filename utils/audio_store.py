"""utils/audio_store.py — Audio por idioma y tipo de unidad, con índice y procedencia (F2).

Layout (arregla el bug 8: los idiomas no se mezclan en disco):

    <root>/<lang>/<kind>/<unit_id>/<sample>.wav
    <root>/<lang>/<kind>/index.tsv
    <root>/<lang>/<kind>/provenance_<run_id>.json   una por corrida, nunca se pisa
    <root>/<lang>/<kind>/runs.json                  lista de corridas (run_id, fecha, muestras)

con `kind` ∈ {words, pseudowords, phonemes, pool_words, phonemes_pool} y `root` = data/audios
por defecto. `pool_words` y `phonemes_pool` son palabras del pool que NO están en el vocabulario
y sus cortes de las clases de fonema con pocos ejemplos: sólo para entrenar al juez de fonemas
(scripts/augment_rare_phonemes.py); el lector no las ve. `mswc_words` son clips de habla real del
Multilingual Spoken Words Corpus (scripts/fetch_mswc.py), sólo para el juez de palabras.
`unit_id` es ASCII: el `word_id`/`pseudo_id` de F1 o el id de fonema (`phoneme_unit_id`,
o el de `data/lexicon/<lang>/units.json` si F1 lo define).

Columnas de index.tsv (una fila por muestra):
    sample_id, unit_id, label, voice (modelo), speaker, voice_id (modelo#hablante, o el modelo
    si es de una sola voz: el id del registro), split, voice_role, params (JSON),
    start_ms, end_ms (corte en el audio fuente; vacíos si no es fonema),
    source_sample (muestra de palabra de la que sale el corte), sr, dur_ms, file (relativo a <lang>/<kind>),
    run_id (corrida que escribió la muestra; su procedencia está en provenance_<run_id>.json).

Los unit_id de palabras y fonemas son por idioma (w_0001 de es no es w_0001 de fr): toda
consulta va con el idioma (el layout ya lo exige).

`clear(lang, kind)` borra sólo `<lang>/<kind>`, nunca todo el árbol.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = ROOT / "data" / "audios"
KINDS = ("words", "pseudowords", "phonemes", "pool_words", "phonemes_pool", "mswc_words")
LANGS = ("es", "fr", "en")
COLUMNS = ["sample_id", "unit_id", "label", "voice", "speaker", "voice_id", "split", "voice_role", "params",
           "start_ms", "end_ms", "source_sample", "sr", "dur_ms", "file", "run_id"]
_ASCII_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def phoneme_unit_id(ph: str, mapping: Optional[dict] = None) -> str:
    """Id ASCII de un fonema: el de `mapping` si está; si no, `ph_` + puntos de código en hex
    (p. ej. tʃ → ph_0074-0283). "sil" → "sil"."""
    if mapping and ph in mapping:
        return mapping[ph]
    if ph == "sil":
        return "sil"
    return "ph_" + "-".join(f"{ord(c):04x}" for c in ph)


def voice_id_of(model: str, speaker: Optional[object] = None) -> str:
    """Id de voz del registro: `modelo#hablante`, o el modelo solo si es de una voz."""
    return model if speaker is None or speaker == "" else f"{model}#{speaker}"


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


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
        with AudioStore(root, "es", "words", run_id="...") as st:
            st.add(unit_id, sample, audio, sr, voice=..., ...)
        st.write_provenance({...})
    Una muestra con el mismo sample_id reemplaza a la anterior (y queda con el run_id nuevo).
    Cada corrida escribe su propia procedencia (`provenance_<run_id>.json`) y se anota en
    `runs.json`; las filas de corridas anteriores conservan su run_id.
    """

    def __init__(self, root: Path | str, lang: str, kind: str, run_id: Optional[str] = None):
        self.root, self.lang, self.kind = Path(root), lang, kind
        self.run_id = check_id(run_id or new_run_id(), "run_id")
        self.dir = kind_dir(root, lang, kind)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, dict] = {r["sample_id"]: r for r in read_index(root, lang, kind)}
        self.n_written = 0

    def add(self, unit_id: str, sample: str, audio: np.ndarray, sr: int, *, label: str = "",
            voice: str = "", speaker: Optional[object] = None, split: str = "", voice_role: str = "",
            params: Optional[dict] = None, start_ms: Optional[float] = None, end_ms: Optional[float] = None,
            source_sample: str = "", voice_id: Optional[str] = None) -> dict:
        check_id(unit_id, "unit_id")
        check_id(sample, "sample")
        rel = f"{unit_id}/{sample}.wav"
        write_wav(self.dir / rel, audio, sr)
        row = {
            "sample_id": f"{unit_id}/{sample}", "unit_id": unit_id, "label": label, "voice": voice,
            "speaker": "" if speaker is None else str(speaker),
            "voice_id": voice_id if voice_id is not None else (voice_id_of(voice, speaker) if voice else ""),
            "split": split, "voice_role": voice_role,
            "params": json.dumps(params or {}, sort_keys=True, ensure_ascii=False),
            "start_ms": "" if start_ms is None else f"{start_ms:.2f}",
            "end_ms": "" if end_ms is None else f"{end_ms:.2f}",
            "source_sample": source_sample, "sr": str(sr),
            "dur_ms": f"{len(audio) / sr * 1000:.2f}", "file": rel, "run_id": self.run_id,
        }
        self.rows[row["sample_id"]] = row
        self.n_written += 1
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
        """Escribe provenance_<run_id>.json (no pisa la de otras corridas) y anota la corrida
        en runs.json."""
        p = self.dir / f"provenance_{self.run_id}.json"
        n_run = sum(1 for r in self.rows.values() if r.get("run_id") == self.run_id)
        p.write_text(json.dumps({"lang": self.lang, "kind": self.kind, "run_id": self.run_id,
                                 "n_samples": len(self.rows), "n_samples_written": self.n_written,
                                 "n_samples_index_from_run": n_run, **prov},
                                ensure_ascii=False, indent=1, default=str))
        runs = read_runs(self.root, self.lang, self.kind)
        runs = [r for r in runs if r.get("run_id") != self.run_id]
        runs.append({"run_id": self.run_id, "created": prov.get("created", datetime.now().isoformat(timespec="seconds")),
                     "commit": prov.get("commit"), "n_samples_written": self.n_written,
                     "provenance": p.name})
        (self.dir / "runs.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1, default=str))
        return p

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.save_index()
        return False


def read_runs(root: Path | str, lang: str, kind: str) -> list[dict]:
    p = kind_dir(root, lang, kind) / "runs.json"
    return json.loads(p.read_text()) if p.exists() else []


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
