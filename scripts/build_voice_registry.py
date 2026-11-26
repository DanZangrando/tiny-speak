"""Filtro de calidad de voces de Piper y armado del registro por idioma (F2).

1. Mide cada voz bajada con las 20 palabras del piloto (parámetros por defecto de la voz):
   SNR estimada, duración por fonema, silencio inicial, fallas de alineación y F0 mediana
   (género estimado). Umbrales en utils/piper_synth.QUALITY_THRESHOLDS.
2. En en_US-libritts_r-medium (904 hablantes) mide una muestra al azar con semilla.
3. Por idioma elige hasta 6 voces que pasan el filtro, con género balanceado (3 F + 3 M), al
   azar con semilla cuando sobran; 2 de ellas (1 F + 1 M) quedan para test de hablante no visto.
4. Escribe experiments/voices/quality.json y data/voices/registry.json.

Uso:
  .venv/bin/python scripts/build_voice_registry.py [--libritts-screen 60] [--seed 0]
No baja voces: los .onnx de DOWNLOADED tienen que estar en data/voices/
(https://huggingface.co/rhasspy/piper-voices, md5 del índice voices.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.piper_synth import (  # noqa: E402
    QUALITY_THRESHOLDS, REGISTRY_PATH, VOICES_DIR, PiperSynth, VoiceEntry, evaluate_voice, gender_from_f0,
)
from utils.provenance import git_info, package_versions, voice_files  # noqa: E402

LIBRITTS = "en_US-libritts_r-medium"
TARGET_PER_LANG = 6  # 3 F + 3 M; el francés no llega (ver estado)
TARGET_TEST = 2

# Voces bajadas que no son multivoz grande: (lang, modelo, speaker_id, nombre)
DOWNLOADED = [
    ("es", "es_AR-daniela-high", None, "daniela"),
    ("es", "es_MX-claude-high", None, "claude"),
    ("es", "es_MX-ald-medium", None, "ald"),
    ("es", "es_ES-davefx-medium", None, "davefx"),
    ("es", "es_ES-sharvard-medium", 0, "sharvard_M"),
    ("es", "es_ES-sharvard-medium", 1, "sharvard_F"),
    ("es", "es_ES-carlfm-x_low", None, "carlfm"),
    ("es", "es_ES-mls_10246-low", None, "mls_10246"),
    ("es", "es_ES-mls_9972-low", None, "mls_9972"),
    ("fr", "fr_FR-upmc-medium", 0, "jessica"),
    ("fr", "fr_FR-upmc-medium", 1, "pierre"),
    ("fr", "fr_FR-siwis-medium", None, "siwis"),
    ("fr", "fr_FR-tom-medium", None, "tom"),
    ("fr", "fr_FR-gilles-low", None, "gilles"),
    ("fr", "fr_FR-mls_1840-low", None, "mls_1840"),
]
# Género del corpus cuando la F0 queda en la franja sin asignar (150–170 Hz). SIWIS es una
# sola hablante (Honnet et al. 2017).
GENDER_FROM_CORPUS = {"fr_FR-siwis-medium": "F"}
# fr_FR-mls-medium (125 hablantes): se miden algunos para documentar el descarte.
MLS_FR_PROBE = [0, 1, 2, 10, 50]


def git_commit() -> dict:
    """Commit, `dirty` según `git status --porcelain` (preparados, sin preparar y sin
    seguimiento), lista de archivos tocados y diff stat contra HEAD."""
    return git_info(ROOT)


def voice_id(model, spk):
    return model if spk is None else f"{model}#{spk}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libritts-screen", type=int, default=60, help="hablantes de libritts_r a medir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quality-out", default=str(ROOT / "experiments" / "voices" / "quality.json"))
    ap.add_argument("--registry-out", default=str(REGISTRY_PATH))
    args = ap.parse_args()

    synth = PiperSynth()
    results = []

    def run(lang, model, spk, name):
        e = VoiceEntry(voice_id(model, spk), lang, model, spk, name)
        r = evaluate_voice(synth, e)
        r["speaker_name"] = name
        r["gender_f0"] = gender_from_f0(r["metrics"]["f0_median_hz"])
        results.append(r)
        print(f"{r['voice_id']:34s} pasa={r['pass']!s:5s} {r['metrics']} {r['reasons']}", flush=True)
        return r

    for lang, model, spk, name in DOWNLOADED:
        run(lang, model, spk, name)
    for spk in MLS_FR_PROBE:
        names = {v: k for k, v in json.loads((VOICES_DIR / "fr_FR-mls-medium.onnx.json").read_text())["speaker_id_map"].items()}
        run("fr", "fr_FR-mls-medium", spk, names.get(spk))

    lt_cfg = json.loads((VOICES_DIR / f"{LIBRITTS}.onnx.json").read_text())
    lt_names = {v: k for k, v in lt_cfg["speaker_id_map"].items()}
    rng = np.random.default_rng(args.seed)
    screen = sorted(rng.choice(lt_cfg["num_speakers"], size=args.libritts_screen, replace=False).tolist())
    lt_results = [run("en", LIBRITTS, int(s), lt_names.get(int(s))) for s in screen]

    for r in results:
        if r["gender_f0"] is None and r["model"] in GENDER_FROM_CORPUS:
            r["gender"], r["gender_source"] = GENDER_FROM_CORPUS[r["model"]], "corpus (F0 ambigua)"
        else:
            r["gender"], r["gender_source"] = r["gender_f0"], "f0_estimado"

    # Selección por idioma: al azar (con semilla) entre las que pasan, hasta 3 F + 3 M;
    # test = 1 F + 1 M, también al azar. fr_FR-mls sólo se midió para documentar el descarte.
    chosen = {}
    for lang in ("es", "fr", "en"):
        ok = [r for r in results if r["lang"] == lang and r["pass"] and r["model"] != "fr_FR-mls-medium"]
        for g in ("F", "M"):
            pool = [r for r in ok if r["gender"] == g]
            idx = sorted(rng.permutation(len(pool))[:TARGET_PER_LANG // 2])
            test = int(rng.integers(len(idx))) if idx else None
            for k, i in enumerate(idx):
                chosen[pool[i]["voice_id"]] = "test" if k == test else "train"

    thresholds = dict(QUALITY_THRESHOLDS)
    g = git_commit()
    quality = {
        "fecha": str(date.today()), "created": datetime.now().isoformat(timespec="seconds"),
        "commit": g["commit"], "dirty": g["dirty"], "git_status": g["status"], "diff_stat": g["diff_stat"],
        "script": "scripts/build_voice_registry.py", "argv": sys.argv[1:],
        "versions": package_versions(("piper-tts", "onnxruntime", "numpy", "librosa")),
        "voice_files": voice_files(VOICES_DIR, {r["model"] for r in results}),
        "seed": args.seed, "palabras_de_prueba": "utils/piper_synth.PROBE_WORDS (20 por idioma, las del piloto)",
        "parametros_sintesis": "por defecto de cada voz", "umbrales": thresholds,
        "genero": "estimado por F0 mediana (pYIN): ≥170 Hz F, ≤150 Hz M, en el medio sin asignar",
        "nota_snr": "La SNR estimada sin referencia no separa a fr_FR-mls (su ruido no queda en el piso); "
                    "la descarta la duración por fonema. Falta escucha humana.",
        "resumen": {
            "medidas": len(results),
            "pasan": sum(r["pass"] for r in results),
            "libritts_medidos": len(lt_results),
            "libritts_pasan": sum(r["pass"] for r in lt_results),
            "libritts_pasan_por_genero": {g: sum(r["pass"] and r["gender_f0"] == g for r in lt_results)
                                          for g in ("F", "M", None)},
        },
        "voces": results,
    }
    Path(args.quality_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.quality_out).write_text(json.dumps(quality, ensure_ascii=False, indent=1, default=str))

    # ---- registro ----
    voices = []
    for r in results:
        if r["model"] == LIBRITTS and r["voice_id"] not in chosen:
            continue  # los hablantes medidos y no elegidos quedan sólo en quality.json
        if r["model"] == "fr_FR-mls-medium":
            continue
        notes = "" if r["pass"] else "descartada por el filtro: " + "; ".join(r["reasons"])
        if r["pass"] and r["voice_id"] not in chosen:
            notes = "pasa el filtro pero sobra para el reparto 3 F + 3 M"
        voices.append({
            "voice_id": r["voice_id"], "lang": r["lang"], "model": r["model"], "speaker_id": r["speaker_id"],
            "speaker_name": r["speaker_name"], "gender": r["gender"], "gender_source": r["gender_source"],
            "f0_median_hz": r["metrics"]["f0_median_hz"], "role": chosen.get(r["voice_id"], "train"),
            "enabled": r["voice_id"] in chosen, "notes": notes,
        })
    voices.append({
        "voice_id": "fr_FR-mls-medium", "lang": "fr", "model": "fr_FR-mls-medium", "speaker_id": None,
        "speaker_name": None, "gender": None, "gender_source": None, "role": "train", "enabled": False,
        "notes": f"descartada: fonemas de 185–325 ms de mediana en los {len(MLS_FR_PROBE)} hablantes medidos "
                 "y ruido de fondo audible (PLAN_DATOS §6)",
    })

    n_lang = {l: sum(1 for v in voices if v["lang"] == l and v["enabled"]) for l in ("es", "fr", "en")}
    g_lang = {l: dict(sorted(Counter(str(v["gender"]) for v in voices if v["lang"] == l and v["enabled"]).items()))
              for l in ("es", "fr", "en")}
    registry = {
        "version": 1,
        "fecha": str(date.today()),
        "generado_por": "scripts/build_voice_registry.py",
        "commit": g["commit"], "dirty": g["dirty"],
        "calidad": "experiments/voices/quality.json",
        "plan": {"voces_por_idioma": TARGET_PER_LANG, "test": TARGET_TEST,
                 "genero": "mismo reparto en los tres idiomas", "fuente": "PLAN_DATOS.md §2, PLAN_IPA.md F2"},
        "estado": {
            "es": f"{n_lang['es']} de {TARGET_PER_LANG}. carlfm (x_low) y las dos MLS no pasan el filtro.",
            "fr": f"{n_lang['fr']} de {TARGET_PER_LANG}: son todas las voces francesas de Piper que pasan el "
                  "filtro (gilles, mls_1840 y fr_FR-mls fallan por duración). Con 2 de test quedan 2 de "
                  "entrenamiento. Decisión pendiente: igualar los tres idiomas a 4, o aceptar la diferencia.",
            "en": f"{n_lang['en']} de {TARGET_PER_LANG} (libritts_r). Comparten vocoder: riesgo 2 de PLAN_DATOS.",
        },
        "voices": voices,
        "genero_por_idioma_f0": g_lang,
        "licencias": "Atribuir cada voz según su MODEL_CARD (CC BY / CC BY-SA / Apache, PLAN_DATOS §2 y §5).",
    }
    Path(args.registry_out).write_text(json.dumps(registry, ensure_ascii=False, indent=1))
    print(json.dumps(quality["resumen"], ensure_ascii=False))
    print(f"-> {args.quality_out}\n-> {args.registry_out}")


if __name__ == "__main__":
    main()
