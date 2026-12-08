"""Qué datos hay en disco (audio, letras, reglas) y vistas para el navegador (letras, espectrogramas).

Lee lo que escriben los scripts del repo; no genera nada. Los conteos salen de los índices
y manifiestos, no de la app.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from api.paths import DATA
from api.states import LANGUAGE_ORDER

LETTERS = DATA / "visual" / "letters"
LEXICON = DATA / "lexicon"
AUDIO_KINDS_STATUS = ("words", "phonemes", "mswc_words", "mswc_phonemes")

_cache: dict[tuple, tuple[float, object]] = {}


def _cached(path: Path, build):
    key = (str(path), build.__name__)
    mtime = path.stat().st_mtime
    hit = _cache.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    val = build(path)
    _cache[key] = (mtime, val)
    return val


def _state(present: int, expected: int) -> str:
    if expected == 0:
        return "empty"
    if present == 0:
        return "missing"
    return "ok" if present >= expected else "partial"


def status() -> dict:
    """Por idioma: índices de audio, letras y reglas en disco. Lo que falta, con su script."""
    from api import audio_index

    per_lang = []
    missing = []
    for lang in LANGUAGE_ORDER:
        audio = []
        for kind in AUDIO_KINDS_STATUS:
            p = audio_index.index_path(lang, kind)
            audio.append({"kind": kind, "label": audio_index.KIND_LABELS[kind], "exists": p.exists(),
                          "path": f"data/audios/{lang}/{kind}/index.tsv", "state": "ok" if p.exists() else "missing"})
        letters = letters_for(lang)
        rows = [r for r in _letters_index() if r["letter"] in set(letters)]
        import workspace

        rules = workspace.rules_path(lang) if workspace.in_experiment() else LEXICON / lang / "letter_rules.json"
        per_lang.append({"language": lang, "audio": audio,
                         "letters": {"n_letters": len(letters), "images": len(rows), "state": _state(len(rows), len(letters))},
                         "rules": {"exists": rules.exists(), "path": f"data/lexicon/{lang}/letter_rules.json",
                                   "state": "ok" if rules.exists() else "missing"}})
        for a in audio:
            if not a["exists"]:
                missing.append({"what": f"{a['label']} ({lang})", "path": a["path"], "route": "/datos/audio"})
        if not rules.exists():
            missing.append({"what": f"Reglas por letra ({lang})", "path": f"data/lexicon/{lang}/letter_rules.json", "route": "/datos/reglas"})
    if not (LETTERS / "index.tsv").exists():
        missing.append({"what": "Imágenes de letras", "path": "data/visual/letters/index.tsv", "route": "/datos/letras"})
    return {"languages": per_lang, "missing": missing}


# ---------------------------------------------------------------------------
# Letras sueltas (p_render → d_img)
# ---------------------------------------------------------------------------


def _load_letters(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:  # todo como texto: «0061» no es 61
        return list(csv.DictReader(fh, delimiter="\t"))


def _letters_index() -> list[dict]:
    p = LETTERS / "index.tsv"
    return _cached(p, _load_letters) if p.exists() else []


def letters_for(lang: str) -> list[str]:
    """Letras del idioma: las de units.json (las mismas que usa TinyEyes)."""
    p = LEXICON / lang / "units.json"
    if not p.exists():
        return []
    u = json.loads(p.read_text(encoding="utf-8"))
    return [x["letter"] for x in u.get("letters", [])]


def letters(lang: str) -> dict:
    if lang not in LANGUAGE_ORDER:
        raise KeyError(lang)
    man_p = LETTERS / "manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else None
    letters_l = letters_for(lang)
    rows = [r for r in _letters_index() if r["letter"] in set(letters_l)]
    counts: dict[str, dict[str, int]] = {}
    for r in rows:
        c = counts.setdefault(r["letter"], {})
        c[r["split"]] = c.get(r["split"], 0) + 1
    return {"lang": lang, "exists": bool(rows), "index_path": "data/visual/letters/index.tsv",
            "manifest_path": "data/visual/letters/manifest.json",
            "manifest": {k: manifest.get(k) for k in ("created", "script", "commit", "dirty", "params", "split")} if manifest else None,
            "groups": {g: v.get("kind") for g, v in (manifest or {}).get("groups", {}).items()},
            "letters": [{"letter": l, "counts": counts.get(l, {})} for l in letters_l], "n_images": len(rows)}


def letter_samples(lang: str, letter: str, split: str | None = None, limit: int = 48) -> dict:
    if lang not in LANGUAGE_ORDER:
        raise KeyError(lang)
    rows = [r for r in _letters_index() if r["letter"] == letter and (not split or r["split"] == split)]
    keep = ("file", "split", "group", "group_kind", "font", "size", "rotation", "noise")
    return {"lang": lang, "letter": letter, "total": len(rows), "samples": [{k: r.get(k) for k in keep} for r in rows[:limit]]}


def letter_image(file: str) -> Path:
    """PNG de una letra; sólo dentro de data/visual/letters/."""
    base = LETTERS.resolve()
    path = (LETTERS / file).resolve()
    if path.suffix != ".png" or not path.is_relative_to(base) or not path.is_file():
        raise KeyError(file)
    return path


# ---------------------------------------------------------------------------
# Espectrogramas
# ---------------------------------------------------------------------------


def audio_preview_png(path: Path | bytes, view: str, marks: list[tuple[float, float, str]] | None = None) -> bytes:
    """Forma de onda o espectrograma mel, calculado en Python con librosa. `marks`: segmentos
    (inicio_ms, fin_ms, rótulo) que se dibujan encima, p. ej. los cortes de fonema de una palabra."""
    import librosa
    import librosa.display
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from utils.audio import AUDIO_SR

    y, sr = librosa.load(io.BytesIO(path) if isinstance(path, bytes) else str(path), sr=AUDIO_SR)
    fig, ax = plt.subplots(figsize=(6, 2.2), dpi=110)
    if view == "mel":
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, hop_length=128), ref=np.max)
        img = librosa.display.specshow(S, sr=sr, hop_length=128, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
    else:
        librosa.display.waveshow(y, sr=sr, ax=ax, color="#e8743b")
    for i, (start, end, label) in enumerate(marks or []):
        ax.axvspan(start / 1000, end / 1000, color="#1f8a70" if i % 2 else "#2b3a8c", alpha=0.18, lw=0)
        ax.axvline(start / 1000, color="white" if view == "mel" else "#2b3a8c", lw=0.8)
        ax.text((start + end) / 2000, 0.98, label, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=11, color="white" if view == "mel" else "#2b3a8c", fontweight="bold")
    ax.set_xlabel("tiempo (s)")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


