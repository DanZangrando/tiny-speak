"""Reemplaza las 2 voces de test del inglés por modelos de Piper distintos de libritts_r (2026-12-03).

Las 4 voces del inglés eran hablantes de en_US-libritts_r-medium. Las de test no eran voces
nuevas para el juez como en es y fr: compartían modelo y vocoder con las de train, y el juez de
palabras les acertaba 95–97 % (experiments/judges_pilot, quinta ronda). Este script:

1. mide con el filtro de calidad (utils/piper_synth.evaluate_voice) los modelos de un solo
   hablante de CANDIDATES, bajados a data/voices/ con el md5 del índice de rhasspy/piper-voices;
2. elige al azar, con semilla, 1 F + 1 M entre los que pasan y tienen género por F0;
3. en data/voices/registry.json deshabilita los 2 hablantes de libritts_r de test y suma las
   voces nuevas con role = test; en experiments/voices/quality.json agrega las medidas.

No vuelve a correr scripts/build_voice_registry.py: con las medidas de hoy ese sorteo cambia
también las voces de es y fr (carlfm pasa el filtro), y el resto del experimento ya usa las de
2026-11-26. Train del inglés queda igual (libritts_r #29 F, #78 M).

Uso: .venv/bin/python scripts/swap_en_test_voices.py [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.piper_synth import REGISTRY_PATH, PiperSynth, VoiceEntry, evaluate_voice, gender_from_f0  # noqa: E402
from utils.provenance import git_info, voice_files  # noqa: E402

LIBRITTS = "en_US-libritts_r-medium"
QUALITY_PATH = ROOT / "experiments" / "voices" / "quality.json"
CANDIDATES = [  # (modelo, nombre)
    ("en_US-lessac-medium", "lessac"), ("en_US-amy-medium", "amy"), ("en_US-hfc_female-medium", "hfc_female"),
    ("en_US-ryan-medium", "ryan"), ("en_US-joe-medium", "joe"), ("en_US-hfc_male-medium", "hfc_male"),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    synth = PiperSynth()
    results = []
    for model, name in CANDIDATES:
        r = evaluate_voice(synth, VoiceEntry(model, "en", model, None, name))
        r["speaker_name"] = name
        r["gender_f0"] = r["gender"] = gender_from_f0(r["metrics"]["f0_median_hz"])
        r["gender_source"] = "f0_estimado"
        results.append(r)
        print(f"{model:28s} pasa={r['pass']!s:5s} género={r['gender']} {r['reasons']}", flush=True)

    rng = np.random.default_rng(args.seed)
    picked = {}
    for g in ("F", "M"):
        pool = [r for r in results if r["pass"] and r["gender"] == g]
        if not pool:
            raise SystemExit(f"ninguna candidata {g} pasa el filtro")
        picked[g] = pool[int(rng.integers(len(pool)))]
    print("test:", {g: r["voice_id"] for g, r in picked.items()})

    reg = json.loads(REGISTRY_PATH.read_text())
    old_test = [v["voice_id"] for v in reg["voices"] if v["lang"] == "en" and v["enabled"] and v["role"] == "test"]
    for v in reg["voices"]:
        if v["voice_id"] in old_test:
            v["enabled"] = False
            v["notes"] = ("test hasta 2026-12-03; reemplazada por un modelo distinto de libritts_r "
                          "(scripts/swap_en_test_voices.py)")
    reg["voices"] = [v for v in reg["voices"] if v["voice_id"] not in {m for m, _ in CANDIDATES}]
    for r in results:
        chosen = any(p["voice_id"] == r["voice_id"] for p in picked.values())
        reg["voices"].append({
            "voice_id": r["voice_id"], "lang": "en", "model": r["model"], "speaker_id": None,
            "speaker_name": r["speaker_name"], "gender": r["gender"], "gender_source": r["gender_source"],
            "f0_median_hz": r["metrics"]["f0_median_hz"], "role": "test", "enabled": chosen,
            "notes": "" if chosen else ("candidata a test no sorteada" if r["pass"] and r["gender"]
                                        else "descartada: " + ("; ".join(r["reasons"]) or "F0 sin género asignado")),
        })
    g = git_info(ROOT)
    reg["estado"]["en"] = ("4 de 4: train de libritts_r (#29 F, #78 M; comparten vocoder, riesgo 2 de PLAN_DATOS); "
                           f"test de modelos de un solo hablante ({picked['F']['voice_id']}, {picked['M']['voice_id']}) "
                           "desde 2026-12-03, para que sean voces nuevas como en es y fr.")
    reg["cambios"] = reg.get("cambios", []) + [{
        "fecha": datetime.now().isoformat(timespec="seconds"), "script": "scripts/swap_en_test_voices.py",
        "commit": g["commit"], "dirty": g["dirty"], "seed": args.seed,
        "test_en_antes": old_test, "test_en_ahora": [picked["F"]["voice_id"], picked["M"]["voice_id"]],
    }]
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=1))

    q = json.loads(QUALITY_PATH.read_text())
    q["voces"] = [v for v in q["voces"] if v["voice_id"] not in {m for m, _ in CANDIDATES}] + results
    q["voice_files"] = {**q.get("voice_files", {}), **voice_files(ROOT / "data" / "voices", {m for m, _ in CANDIDATES})}
    q["candidatas_test_en"] = {"fecha": datetime.now().isoformat(timespec="seconds"), "commit": g["commit"],
                               "script": "scripts/swap_en_test_voices.py", "seed": args.seed,
                               "modelos": [m for m, _ in CANDIDATES]}
    QUALITY_PATH.write_text(json.dumps(q, ensure_ascii=False, indent=1, default=str))
    print(f"-> {REGISTRY_PATH}\n-> {QUALITY_PATH}")


if __name__ == "__main__":
    main()
