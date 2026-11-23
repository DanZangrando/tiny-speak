"""Filtro de calidad de voces de Piper y armado del registro por idioma (F2).

1. Mide cada voz bajada con las 20 palabras del piloto (parámetros por defecto de la voz):
   SNR estimada, duración por fonema, silencio inicial, fallas de alineación y F0 mediana
   (género estimado). Umbrales en utils/piper_synth.QUALITY_THRESHOLDS.
2. En en_US-libritts_r-medium (904 hablantes) mide una muestra al azar con semilla y elige
   9 hablantes que pasan el filtro con género estimado balanceado (5 F + 4 M), 2 de ellos
   (1 F + 1 M) para test de hablante no visto.
3. Escribe experiments/voices/quality.json y data/voices/registry.json, con la lista de
   voces que faltan bajar (tamaños del índice voices.json de Piper).

Uso:
  .venv/bin/python scripts/build_voice_registry.py --voices-index RUTA/voices.json \
      [--libritts-screen 60] [--seed 0]
No baja voces. voices.json: https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json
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
TARGET_PER_LANG = 9
TARGET_TEST = 2

# Voces bajadas que no son multivoz grande: (lang, modelo, speaker_id, nombre)
DOWNLOADED = [
    ("es", "es_AR-daniela-high", None, "daniela"),
    ("es", "es_MX-claude-high", None, "claude"),
    ("fr", "fr_FR-upmc-medium", 0, "jessica"),
    ("fr", "fr_FR-upmc-medium", 1, "pierre"),
]
# fr_FR-mls-medium (125 hablantes): se miden algunos para documentar el descarte.
MLS_FR_PROBE = [0, 1, 2, 10, 50]

# Candidatas a bajar, por idioma (del índice de Piper). Género: lo que sugiere el nombre o el
# corpus; se confirma con F0 al bajarlas.
CANDIDATES = {
    "es": [
        ("es_MX-ald-medium", "probable M (nombre)", "es-419 como las bajadas"),
        ("es_ES-davefx-medium", "probable M (nombre)", "espeak 'es': distinción θ/s; se le pasa IPA es-419 (sesea), escuchar"),
        ("es_ES-sharvard-medium", "2 hablantes (corpus Sharvard: F y M)", "espeak 'es'; escuchar"),
        ("es_ES-carlfm-x_low", "probable M (nombre)", "x_low: 16 kHz, calidad baja"),
        ("es_ES-mls_10246-low", "desconocido", "low; MLS puede tener ruido como fr_FR-mls"),
        ("es_ES-mls_9972-low", "desconocido", "low; MLS puede tener ruido como fr_FR-mls"),
    ],
    "fr": [
        ("fr_FR-siwis-medium", "F (corpus SIWIS)", ""),
        ("fr_FR-tom-medium", "probable M (nombre)", ""),
        ("fr_FR-gilles-low", "probable M (nombre)", "low"),
        ("fr_FR-mls_1840-low", "desconocido", "low; MLS puede tener ruido"),
    ],
    "en": [
        ("en_US-lessac-medium", "F", "voz única: otro vocoder que libritts (riesgo 2 de PLAN_DATOS)"),
        ("en_US-ryan-medium", "M", "voz única"),
        ("en_US-amy-medium", "F", "voz única"),
        ("en_US-joe-medium", "M", "voz única"),
    ],
}


def git_commit() -> dict:
    """Commit, `dirty` según `git status --porcelain` (preparados, sin preparar y sin
    seguimiento), lista de archivos tocados y diff stat contra HEAD."""
    return git_info(ROOT)


def voice_id(model, spk):
    return model if spk is None else f"{model}#{spk}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voices-index", required=True, help="voices.json del índice de Piper")
    ap.add_argument("--libritts-screen", type=int, default=60, help="hablantes de libritts_r a medir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quality-out", default=str(ROOT / "experiments" / "voices" / "quality.json"))
    ap.add_argument("--registry-out", default=str(REGISTRY_PATH))
    args = ap.parse_args()

    index = json.loads(Path(args.voices_index).read_text())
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

    # Selección en inglés: al azar (con semilla) entre las que pasan, 5 F + 4 M; test = 1 F + 1 M.
    ok = [r for r in lt_results if r["pass"]]
    pick = {}
    for g, n in (("F", 5), ("M", 4)):
        pool = [r for r in ok if r["gender_f0"] == g]
        idx = rng.permutation(len(pool))[:n]
        pick[g] = [pool[i] for i in sorted(idx)]
    chosen = []
    for g in ("F", "M"):
        for j, r in enumerate(pick[g]):
            chosen.append((r, "test" if j == 0 else "train"))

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
            "libritts_pasan": len(ok),
            "libritts_pasan_por_genero": {g: sum(r["gender_f0"] == g for r in ok) for g in ("F", "M", None)},
        },
        "voces": results,
    }
    Path(args.quality_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.quality_out).write_text(json.dumps(quality, ensure_ascii=False, indent=1, default=str))

    # ---- registro ----
    by_id = {r["voice_id"]: r for r in results}
    voices = []
    for lang, model, spk, name in DOWNLOADED:
        r = by_id[voice_id(model, spk)]
        voices.append({
            "voice_id": voice_id(model, spk), "lang": lang, "model": model, "speaker_id": spk,
            "speaker_name": name, "gender": r["gender_f0"], "gender_source": "f0_estimado",
            "f0_median_hz": r["metrics"]["f0_median_hz"], "role": "train", "enabled": bool(r["pass"]),
            "notes": "rol test pendiente: el idioma tiene sólo 2 voces bajadas" if lang in ("es", "fr") else "",
        })
    voices.append({
        "voice_id": "fr_FR-mls-medium", "lang": "fr", "model": "fr_FR-mls-medium", "speaker_id": None,
        "speaker_name": None, "gender": None, "gender_source": None, "role": "train", "enabled": False,
        "notes": f"descartada: fonemas de 185–325 ms de mediana en los {len(MLS_FR_PROBE)} hablantes medidos "
                 "y ruido de fondo audible (PLAN_DATOS §6)",
    })
    for r, role in chosen:
        voices.append({
            "voice_id": r["voice_id"], "lang": "en", "model": LIBRITTS, "speaker_id": r["speaker_id"],
            "speaker_name": r["speaker_name"], "gender": r["gender_f0"], "gender_source": "f0_estimado",
            "f0_median_hz": r["metrics"]["f0_median_hz"], "role": role, "enabled": True,
            "notes": "elegida al azar con semilla entre las que pasan el filtro",
        })

    faltan = {}
    for lang, cands in CANDIDATES.items():
        rows = []
        for model, gender, note in cands:
            v = index.get(model)
            if v is None:
                continue
            size = sum(f["size_bytes"] for n, f in v["files"].items() if n.endswith(".onnx"))
            rows.append({"model": model, "num_speakers": v["num_speakers"], "quality": v["quality"],
                         "size_mb": round(size / 1e6), "gender_hint": gender, "notes": note})
        faltan[lang] = rows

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
            "es": f"{n_lang['es']} de {TARGET_PER_LANG} bajadas (daniela, claude; las dos F por F0). Con las 7 "
                  "candidatas de 'faltan' (6 modelos, sharvard trae 2 hablantes) se llega a 9; varias serían M, "
                  "así que el reparto de género se iguala recién al medirlas.",
            "fr": f"{n_lang['fr']} de {TARGET_PER_LANG} (upmc jessica y pierre). Con las 4 candidatas llega a 6: "
                  "sin fr_FR-mls (descartada) Piper no tiene 9 voces francesas. Opciones: igualar a 6 por "
                  "idioma, o medir más hablantes de fr_FR-mls con length_scale corregido.",
            "en": f"{n_lang['en']} de {TARGET_PER_LANG} (libritts_r: 5 F + 4 M por F0, 2 de test). Todas comparten "
                  "vocoder: sumar voces únicas de 'faltan' baja el riesgo 2 de PLAN_DATOS.",
        },
        "voices": voices,
        "faltan": faltan,
        "genero_por_idioma_f0": g_lang,
        "licencias": "Atribuir cada voz según su MODEL_CARD (CC BY / CC BY-SA / Apache, PLAN_DATOS §2 y §5).",
    }
    Path(args.registry_out).write_text(json.dumps(registry, ensure_ascii=False, indent=1))
    print(json.dumps(quality["resumen"], ensure_ascii=False))
    print(f"-> {args.quality_out}\n-> {args.registry_out}")


if __name__ == "__main__":
    main()
