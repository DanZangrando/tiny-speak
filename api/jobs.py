"""Qué corre cada paso. Llama a los paquetes científicos; no agrega ciencia.

Cada ejecutor recibe un `Ctx` y devuelve un dict de salidas (`outputs`).
Con `TINYSPEAK_FAKE_COMPUTE=1` se usa `fake_executor`: el doble de los tests.
"""
from __future__ import annotations

import random
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from api import config_store, runs
from api.paths import DATA, REPO

FIXED_LANGUAGES = ["es", "en", "fr"]


@dataclass
class Ctx:
    run_id: str
    run_dir: Path
    status: dict
    progress: Callable[[float, str], None]

    @property
    def params(self) -> dict:
        return self.status["params"]


# ---------------------------------------------------------------------------
# Generación de datos (portado de pages/00 sin cambiar la lógica)
# ---------------------------------------------------------------------------


def generate_audio(ctx: Ctx) -> dict:
    from utils.audio import generar_variaciones_completas
    from utils.graphemes import get_phoneme_inventory
    from utils.vocabulary import get_diccionario_predefinido

    p = ctx.params
    cfg = config_store.load()
    selected_dict = cfg.get("experiment_config", {}).get("base_dictionary", "animales")
    rangos = {"pitch": list(p["pitch"]), "speed": list(p["speed"]), "volume": list(p["volume"])}

    target = DATA / "audios"
    piper = sorted(target.glob("*/*/index.tsv"))
    if piper:
        # El audio de Piper (F2) vive en data/audios/<lang>/<kind>/; el gTTS lo borraría entero.
        raise RuntimeError(f"data/audios tiene el audio de Piper ({len(piper)} índices): el generador gTTS no lo pisa. "
                           "Se regenera con scripts/generate_audio_piper.py.")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    words_s: dict = {}
    phones_s: dict = {}
    for idx, lang in enumerate(FIXED_LANGUAGES):
        dic = get_diccionario_predefinido(selected_dict, idioma=lang)
        words = dic["palabras"] if dic else []
        phonemes = get_phoneme_inventory(lang)
        total = max(len(words) + len(phonemes), 1)
        done = 0
        words_s[lang], phones_s[lang] = {}, {}
        for w in words:
            words_s[lang][w] = generar_variaciones_completas(w, lang, p["num_variaciones"], rangos=rangos)
            done += 1
            ctx.progress((idx + done / total) / len(FIXED_LANGUAGES), f"Audio {lang}: {w}")
        for ph in phonemes:
            phones_s[lang][ph] = generar_variaciones_completas(ph, lang, p["num_variaciones"], rangos=rangos)
            done += 1
            ctx.progress((idx + done / total) / len(FIXED_LANGUAGES), f"Audio {lang}: unidad {ph}")

    cfg = config_store.load()
    cfg.setdefault("experiment_config", {})["last_run"] = datetime.now().isoformat()
    cfg.setdefault("configuracion_audio", {})["num_variaciones"] = p["num_variaciones"]
    cfg["configuracion_audio"]["rangos"] = rangos
    cfg["generated_samples"] = words_s
    cfg["phoneme_samples"] = phones_s
    config_store.save(cfg)
    return {"words": {l: len(v) for l, v in words_s.items()}, "units": {l: len(v) for l, v in phones_s.items()},
            "dictionary": selected_dict}


def render_graphemes(ctx: Ctx) -> dict:
    from utils.graphemes import get_language_letters, get_phoneme_inventory
    from utils.visual import generate_letter_image, save_image_to_file

    p = ctx.params
    # Como pages/00 en modo "sólo visual": letras de los 3 idiomas + inventario
    chars: set[str] = set()
    for lang in FIXED_LANGUAGES:
        chars.update(get_language_letters(lang))
        chars.update(get_phoneme_inventory(lang))

    target = DATA / "visual"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    samples: dict = {}
    ordered = sorted(chars)
    fmin, fmax = p["font_size"]
    for i, ch in enumerate(ordered):
        variations = []
        for _ in range(p["variations_per_letter"]):
            f_name = random.choice(p["fonts"]) if p["fonts"] else "DejaVu Sans"
            f_size = random.randint(fmin, fmax)
            rot = random.uniform(-p["rotation_range"], p["rotation_range"])
            noi = random.uniform(0, p["noise_level"])
            img = generate_letter_image(ch, font_size=f_size, rotation=rot, noise_level=noi, font_name=f_name)
            if img:
                meta = save_image_to_file(img, ch, {"font": f_name, "font_size": f_size, "rotation": rot, "noise_level": noi})
                if meta:
                    variations.append(meta)
        samples[ch] = variations
        ctx.progress((i + 1) / len(ordered), f"Grafema {ch}")

    cfg = config_store.load()
    vd = cfg.setdefault("visual_dataset", {})
    vd["image_params"] = {"variations_per_letter": p["variations_per_letter"], "fonts": p["fonts"],
                          "font_size_min": fmin, "font_size_max": fmax,
                          "rotation_range": p["rotation_range"], "noise_level": p["noise_level"]}
    vd["generated_images"] = samples
    config_store.save(cfg)
    return {"graphemes": len(samples), "images": sum(len(v) for v in samples.values())}


# ---------------------------------------------------------------------------
# Entrenamientos
# ---------------------------------------------------------------------------

TRAIN_KEYS = ("epochs", "batch_size", "lr", "w_mse", "w_perceptual")


def _train_config(ctx: Ctx, **extra) -> dict:
    p = ctx.params
    conf = {k: p[k] for k in TRAIN_KEYS if k in p}
    conf["architecture"] = {k: v for k, v in p.items() if k not in TRAIN_KEYS}
    conf["split_ratios"] = ctx.status.get("split_ratios") or None
    conf.update(extra)
    return conf


def _ckpt_of(run_id: str) -> str:
    st = runs.get(run_id) or {}
    ck = (st.get("outputs") or {}).get("checkpoint")
    if not ck or not (REPO / ck).exists():
        raise FileNotFoundError(f"La corrida {run_id} no tiene checkpoint en disco.")
    return str(REPO / ck)


def _common(ctx: Ctx) -> dict:
    return {"output_dir": ctx.run_dir, "seed": ctx.status["seed"], "history_path": ctx.run_dir / "history.jsonl",
            "progress_callback": ctx.progress}


def _outputs(ckpt_path: str, ctx: Ctx) -> dict:
    ck = Path(ckpt_path).resolve()
    out = {"checkpoint": str(ck.relative_to(REPO)) if ck.is_relative_to(REPO) else str(ck)}
    ev = ck.parent / "eval_results.pkl"
    if ev.exists():
        out["eval_results"] = str(ev.relative_to(REPO)) if ev.is_relative_to(REPO) else str(ev)
        out["eval_split"] = "val"  # runner.evaluate_and_save evalúa en val (problema 3, sin cambiar)
    return out


def train_ears(ctx: Ctx, use_phonemes: bool) -> dict:
    """Juez de fonemas o de palabras con el audio de Piper (F2). Se evalúa en test con las voces
    que no escuchó y deja judge_gate.json y test_report.json junto al checkpoint."""
    from training.runner import train_judge

    conf = _train_config(ctx)
    path, _ = train_judge(ctx.status["language"], "phonemes" if use_phonemes else "words", conf, **_common(ctx))
    out = _outputs(path, ctx)
    ck = Path(path).resolve()
    for key, name in (("judge_gate", "judge_gate.json"), ("test_report", "test_report.json")):
        f = ck.parent / name
        if f.exists():
            out[key] = str(f.relative_to(REPO)) if f.is_relative_to(REPO) else str(f)
    out["eval_split"] = "test"
    return out


def train_eyes(ctx: Ctx) -> dict:
    from training.runner import train_recognizer

    path, _ = train_recognizer(ctx.status["language"], _train_config(ctx), **_common(ctx))
    return _outputs(path, ctx)


def _allow_unvalidated(ctx: Ctx) -> bool:
    # La API ya exigió el permiso explícito al crear la corrida (runs._resolve_inputs)
    return bool(ctx.status.get("unvalidated_judges"))


def train_speller(ctx: Ctx) -> dict:
    from training.runner import train_reader

    inp = ctx.status["inputs"]
    lis = _ckpt_of(inp["tiny_ears_phonemes"])
    rec = _ckpt_of(inp["tiny_eyes"])
    # Como pages/06: fase g2p en dos etapas; el oyente de fonemas es el mismo listener
    conf = _train_config(ctx, w_dtw=0.0, use_two_stage=True, training_phase="g2p", phoneme_listener_ckpt=lis)
    path, _ = train_reader(ctx.status["language"], listener_ckpt=lis, recognizer_ckpt=rec, config=conf,
                           allow_unvalidated_judge=_allow_unvalidated(ctx), **_common(ctx))
    return _outputs(path, ctx)


def train_reader_p2w(ctx: Ctx) -> dict:
    from training.runner import train_reader

    inp = ctx.status["inputs"]
    speller_run = runs.get(inp["tiny_speller"]) or {}
    ph_run = (speller_run.get("inputs") or {}).get("tiny_ears_phonemes")
    conf = _train_config(ctx, use_two_stage=True, training_phase="p2w",
                         pretrained_speller_ckpt=_ckpt_of(inp["tiny_speller"]),
                         phoneme_listener_ckpt=_ckpt_of(ph_run) if ph_run else None)
    path, _ = train_reader(ctx.status["language"], listener_ckpt=_ckpt_of(inp["tiny_ears_words"]),
                           recognizer_ckpt=_ckpt_of(inp["tiny_eyes"]), config=conf,
                           allow_unvalidated_judge=_allow_unvalidated(ctx), **_common(ctx))
    return _outputs(path, ctx)


EXECUTORS: dict[str, Callable[[Ctx], dict]] = {
    "generate_audio": generate_audio,
    "render_graphemes": render_graphemes,
    "train_ears_phonemes": lambda c: train_ears(c, True),
    "train_ears_words": lambda c: train_ears(c, False),
    "train_eyes": train_eyes,
    "train_speller": train_speller,
    "train_reader": train_reader_p2w,
}


# ---------------------------------------------------------------------------
# Doble para tests y demostración: no toca data/ ni la GPU
# ---------------------------------------------------------------------------


def fake_executor(ctx: Ctx) -> dict:
    import json

    epochs = int(ctx.params.get("epochs", 3))
    delay = float(__import__("os").environ.get("TINYSPEAK_FAKE_DELAY", "0"))
    hist = ctx.run_dir / "history.jsonl"
    for e in range(epochs):
        if (ctx.run_dir / "cancel").exists():
            raise InterruptedError("cancelada")
        row = {"epoch": e, "train_loss": 1.0 / (e + 1), "val_loss": 1.2 / (e + 1), "fake": True}
        with hist.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        ctx.progress((e + 1) / epochs, f"Época {e + 1}/{epochs} (doble)")
        time.sleep(delay)
    return {"fake": True}


def executor_for(step_id: str) -> Callable[[Ctx], dict]:
    from api.paths import fake_compute

    return fake_executor if fake_compute() else EXECUTORS[step_id]
