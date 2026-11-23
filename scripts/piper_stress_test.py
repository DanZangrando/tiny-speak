"""Prueba de acento para F2: ¿se le pasa a Piper el IPA con o sin acento?

5 palabras por idioma × 2 voces × 3 repeticiones, en tres modos (`none`, `regla` y `espeak`,
este último con `utils.piper_synth.plan_stress`, el mismo que usa la generación), sobre la
transcripción normalizada de F1 (`utils.ipa.transcribe`), y error de límites contra wav2vec2
(`utils/alignment_check.py`, revisión fija).
Todo lo que queda en el json lo escribe este script: resultado, decisión (derivada de las
cifras), fecha, commit (con `dirty` y diff stat), versiones, semilla y revisión del alineador.

Uso: .venv/bin/python scripts/piper_stress_test.py experiments/voices/stress_test.json [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from utils import ipa  # noqa: E402
from utils.alignment_check import Wav2Vec2Aligner, boundary_errors, summarize  # noqa: E402
from utils.piper_synth import PiperSynth, VoiceEntry, plan_stress  # noqa: E402
from utils.provenance import git_info, package_versions, voice_files  # noqa: E402

WORDS = {"es": ["perro", "chancho", "queso", "zapato", "fresa"],
         "fr": ["chapeau", "fromage", "maison", "vache", "tasse"],
         "en": ["cat", "ship", "judge", "fish", "bread"]}
VOICES = {"es": [VoiceEntry("es_AR-daniela-high", "es", "es_AR-daniela-high"),
                 VoiceEntry("es_MX-claude-high", "es", "es_MX-claude-high")],
          "fr": [VoiceEntry("fr_FR-upmc-medium#0", "fr", "fr_FR-upmc-medium", 0),
                 VoiceEntry("fr_FR-upmc-medium#1", "fr", "fr_FR-upmc-medium", 1)],
          "en": [VoiceEntry("en_US-libritts_r-medium#0", "en", "en_US-libritts_r-medium", 0),
                 VoiceEntry("en_US-libritts_r-medium#1", "en", "en_US-libritts_r-medium", 1)]}
MODES = ("none", "regla", "espeak")
REPS = 3


def decide(out: dict) -> str:
    t = {m: out[m]["summary"]["total"] for m in MODES}
    so = {m: out[m]["summary"]["sin_oclusivas"] for m in MODES}
    best = min(MODES, key=lambda m: t[m]["error_abs_mediano_ms"])
    vox = out["espeak"]["summary"]["por_voz"]
    better = sum(1 for v in vox if vox[v]["dentro_20ms"] >= out["none"]["summary"]["por_voz"].get(v, {}).get("dentro_20ms", 1))
    f = lambda x: f"{x:.1f}".replace(".", ",")  # noqa: E731
    return (f"Error absoluto mediano: espeak {f(t['espeak']['error_abs_mediano_ms'])} ms, regla "
            f"{f(t['regla']['error_abs_mediano_ms'])} ms, sin acento {f(t['none']['error_abs_mediano_ms'])} ms; "
            f"≤40 ms: {round(100 * t['espeak']['dentro_40ms'])} % / {round(100 * t['regla']['dentro_40ms'])} % / "
            f"{round(100 * t['none']['dentro_40ms'])} % (sin oclusivas {round(100 * so['espeak']['dentro_40ms'])} % / "
            f"{round(100 * so['regla']['dentro_40ms'])} % / {round(100 * so['none']['dentro_40ms'])} %); "
            f"{better} de {len(vox)} voces con espeak igual o mejor que sin acento en ≤20 ms. "
            f"Menor error mediano: {best}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default=str(ROOT / "experiments/voices/stress_test.json"))
    ap.add_argument("--seed", type=int, default=0,
                    help="semilla de numpy/torch (el ruido de VITS lo sortea onnxruntime sin semilla)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        pass

    synth = PiperSynth()
    al = Wav2Vec2Aligner(device=args.device)
    items = {m: [] for m in MODES}
    fails = {m: 0 for m in MODES}
    durs = {m: [] for m in MODES}
    plans = {}
    for lang, words in WORDS.items():
        for w in words:
            t = ipa.transcribe(w, lang)
            units = t.phonemes
            for v in VOICES[lang]:
                for rep in range(REPS):
                    for mode in MODES:
                        sp = plan_stress(units, lang, mode, w)
                        plans[f"{lang}:{w}:{mode}"] = {"index": sp.index, "mark": sp.mark, "source": sp.source,
                                                       "detail": sp.detail}
                        r = synth.synth_units(v, units, None, sp.index, sp.mark)
                        if r.grouped is None:
                            fails[mode] += 1
                            continue
                        durs[mode].append(len(r.audio) / r.sr * 1000)
                        items[mode].append({"voice": f"{lang}:{v.voice_id}", "unit_id": f"{w}#{rep}",
                                            "phonemes": units,
                                            "starts_ms": [s / r.sr * 1000 for _, s, _ in r.grouped.segments],
                                            "audio": r.audio, "sr": r.sr})
    out = {}
    for mode in MODES:
        rows, sk = boundary_errors(items[mode], al)
        out[mode] = {"fallas_alineacion": fails[mode], "salteadas": len(sk),
                     "dur_palabra_mediana_ms": float(np.median(durs[mode])), "summary": summarize(rows)}
        s = out[mode]["summary"]
        print(mode, "fallas", fails[mode], "salteadas", len(sk), "total", s["total"], "sin_ocl", s["sin_oclusivas"])
    g = git_info(ROOT)
    res = {
        "script": "scripts/piper_stress_test.py", "argv": sys.argv[1:],
        "fecha": datetime.now().isoformat(timespec="seconds"), "seed": args.seed,
        "commit": g["commit"], "dirty": g["dirty"], "git_status": g["status"], "diff_stat": g["diff_stat"],
        "versions": {**package_versions(("piper-tts", "onnxruntime", "numpy", "torch", "torchaudio",
                                         "transformers")), "espeak_ng": ipa.espeak_version()},
        "aligner": {"model": al.model_name, "revision": al.revision},
        "voice_files": voice_files(synth.voices_dir, {v.model for vs in VOICES.values() for v in vs}),
        "normalization_version": ipa.NORMALIZATION_VERSION,
        "palabras": WORDS, "repeticiones": REPS, "modos": list(MODES), "acento_por_palabra": plans,
        "nota": "El audio no es idéntico bit a bit entre corridas (ruido de VITS sin semilla).",
        "resultado": out, "decision": decide(out),
    }
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(res["decision"])


if __name__ == "__main__":
    main()
