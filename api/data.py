"""Estado de los datos: qué lista la configuración y qué está realmente en disco."""
from __future__ import annotations

import io
from pathlib import Path

from api import config_store
from api.paths import DATA, REPO
from api.states import DATA_STATES

KINDS = {"words": "generated_samples", "units": "phoneme_samples"}


def _exists(rel: str | None) -> bool:
    return bool(rel) and (REPO / rel).is_file()


def _state(listed: int, present: int) -> str:
    if listed == 0:
        return "empty"
    if present == 0:
        return "missing"
    return "ok" if present >= listed else "partial"


def _count(entries: dict) -> tuple[int, int]:
    files = [e.get("file_path") for v in entries.values() for e in (v or [])]
    return len(files), sum(1 for f in files if _exists(f))


def audio_summary(cfg: dict, lang: str, kind: str) -> dict:
    entries = cfg.get(KINDS[kind], {}).get(lang, {}) or {}
    listed, present = _count(entries)
    st = _state(listed, present)
    return {"language": lang, "kind": kind, "units": len(entries), "files_listed": listed, "files_on_disk": present,
            "state": st, **{"state_label": DATA_STATES[st]["label"]}}


def visual_summary(cfg: dict, lang: str | None = None) -> dict:
    imgs = cfg.get("visual_dataset", {}).get("generated_images", {}) or {}
    if lang:
        from utils.graphemes import get_language_letters

        letters = get_language_letters(lang)
        imgs = {g: v for g, v in imgs.items() if g in letters}
        expected = len(letters)
    else:
        expected = len(imgs)
    listed, present = _count(imgs)
    st = _state(listed, present)
    return {"language": lang, "graphemes": len(imgs), "graphemes_expected": expected, "files_listed": listed,
            "files_on_disk": present, "state": st, "state_label": DATA_STATES[st]["label"]}


def status() -> dict:
    cfg = config_store.load()
    langs = config_store.languages(cfg)
    per_lang = []
    for lang in langs:
        per_lang.append({
            "language": lang,
            "words": audio_summary(cfg, lang, "words"),
            "units": audio_summary(cfg, lang, "units"),
            "visual": visual_summary(cfg, lang),
        })
    missing = []
    if any(p["words"]["state"] in ("missing", "empty") or p["units"]["state"] in ("missing", "empty") for p in per_lang):
        missing.append({"what": "Audio de palabras y unidades", "route": "/datos/audio", "step": "generate_audio"})
    if any(p["visual"]["state"] in ("missing", "empty") for p in per_lang):
        missing.append({"what": "Imágenes de grafemas", "route": "/datos/letras", "step": "render_graphemes"})
    legacy = legacy_checkpoints()
    return {"languages": per_lang, "missing": missing,
            "legacy": {"meta_files": len(legacy), "ckpt_on_disk": sum(1 for x in legacy if x["ckpt_exists"])}}


# ---------------------------------------------------------------------------
# Diccionarios
# ---------------------------------------------------------------------------


def dictionaries() -> list[dict]:
    from utils.vocabulary import DICCIONARIOS_METADATA, get_diccionario_predefinido

    out = []
    for key, meta in DICCIONARIOS_METADATA.items():
        counts = {}
        for lang in ("es", "fr", "en"):
            d = get_diccionario_predefinido(key, idioma=lang)
            counts[lang] = len(d["palabras"]) if d else 0
        out.append({"key": key, "name": meta.get("nombre", key), "description": meta.get("descripcion", ""),
                    "counts": counts, "balanced": len(set(counts.values())) == 1})
    return out


def dictionary_words(key: str, lang: str) -> list[str]:
    from utils.vocabulary import get_diccionario_predefinido

    d = get_diccionario_predefinido(key, idioma=lang)
    return d["palabras"] if d else []


# ---------------------------------------------------------------------------
# Muestras
# ---------------------------------------------------------------------------


def audio_units(lang: str, kind: str) -> list[dict]:
    cfg = config_store.load()
    entries = cfg.get(KINDS[kind], {}).get(lang, {}) or {}
    out = []
    for unit, vars_ in entries.items():
        listed = len(vars_ or [])
        present = sum(1 for e in vars_ or [] if _exists(e.get("file_path")))
        out.append({"unit": unit, "files_listed": listed, "files_on_disk": present})
    return out


def audio_samples(lang: str, kind: str, unit: str) -> list[dict]:
    cfg = config_store.load()
    vars_ = cfg.get(KINDS[kind], {}).get(lang, {}).get(unit, []) or []
    out = []
    for i, e in enumerate(vars_):
        out.append({"sample_id": f"audio|{lang}|{kind}|{unit}|{i}", "index": i, "exists": _exists(e.get("file_path")),
                    **{k: e.get(k) for k in ("file_path", "tipo", "duracion_ms", "pitch_factor", "speed_factor", "volume_factor", "metodo_sintesis")}})
    return out


def visual_graphemes(lang: str | None) -> list[dict]:
    cfg = config_store.load()
    imgs = cfg.get("visual_dataset", {}).get("generated_images", {}) or {}
    keys = list(imgs.keys())
    if lang:
        from utils.graphemes import get_language_letters

        letters = get_language_letters(lang)
        keys = [g for g in letters]
    out = []
    for g in keys:
        vars_ = imgs.get(g, []) or []
        out.append({"grapheme": g, "files_listed": len(vars_), "files_on_disk": sum(1 for e in vars_ if _exists(e.get("file_path")))})
    return out


def visual_samples(grapheme: str) -> list[dict]:
    cfg = config_store.load()
    vars_ = cfg.get("visual_dataset", {}).get("generated_images", {}).get(grapheme, []) or []
    return [{"sample_id": f"img|{grapheme}|{i}", "index": i, "exists": _exists(e.get("file_path")),
             "file_path": e.get("file_path"), "params": e.get("params", {})} for i, e in enumerate(vars_)]


def resolve_sample(sample_id: str) -> Path:
    """sample_id → archivo dentro de data/. KeyError si no existe en la configuración."""
    cfg = config_store.load()
    parts = sample_id.split("|")
    try:
        if parts[0] == "audio" and len(parts) == 5:
            _, lang, kind, unit, idx = parts
            entry = cfg[KINDS[kind]][lang][unit][int(idx)]
        elif parts[0] == "img" and len(parts) == 3:
            _, g, idx = parts
            entry = cfg["visual_dataset"]["generated_images"][g][int(idx)]
        else:
            raise KeyError(sample_id)
    except (KeyError, IndexError, ValueError) as exc:
        raise KeyError(sample_id) from exc
    path = (REPO / entry["file_path"]).resolve()
    if not path.is_relative_to(DATA.resolve()):
        raise KeyError(sample_id)
    return path


def audio_preview_png(path: Path, view: str, marks: list[tuple[float, float, str]] | None = None) -> bytes:
    """Forma de onda o espectrograma mel, calculado en Python con librosa. `marks`: segmentos
    (inicio_ms, fin_ms, rótulo) que se dibujan encima, p. ej. los cortes de fonema de una palabra."""
    import librosa
    import librosa.display
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from utils.audio import AUDIO_SR

    y, sr = librosa.load(str(path), sr=AUDIO_SR)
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


# ---------------------------------------------------------------------------
# Checkpoints legados (data/checkpoints/<modelo>/<idioma>/*.ckpt.meta.json)
# ---------------------------------------------------------------------------


def legacy_checkpoints(model_type: str | None = None, lang: str | None = None) -> list[dict]:
    import json

    base = DATA / "checkpoints"
    out = []
    if not base.exists():
        return out
    for meta_path in sorted(base.glob("*/*/*.ckpt.meta.json")):
        mt, lg = meta_path.parent.parent.name, meta_path.parent.name
        if (model_type and mt != model_type) or (lang and lg != lang):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        ckpt = meta_path.with_name(meta_path.name.replace(".meta.json", ""))
        out.append({"id": f"legacy:{mt}/{lg}/{ckpt.name}", "model_type": mt, "language": lg, "file": ckpt.name,
                    "date": meta.get("date"), "timestamp": meta.get("timestamp"), "ckpt_exists": ckpt.exists(),
                    "config": {k: v for k, v in (meta.get("config") or {}).items() if k not in ("classes", "vocab")},
                    "n_classes": len((meta.get("config") or {}).get("classes") or (meta.get("config") or {}).get("vocab") or []),
                    "metrics": meta.get("metrics") or {}, "history": meta.get("history") or []})
    out.sort(key=lambda x: x.get("timestamp") or 0, reverse=True)
    return out
