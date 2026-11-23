"""Prueba de acento para F2: ¿se le pasa a Piper el IPA con o sin ˈ?

5 palabras por idioma × 2 voces × 3 repeticiones, con y sin acento (el de espeak, delante de
su vocal), y error de límites contra wav2vec2 (utils/alignment_check.py).
Resultado y decisión: experiments/voices/stress_test.json.

Uso: .venv/bin/python scripts/piper_stress_test.py experiments/voices/stress_test.json
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from pilot_piper import espeak_phonemes
from utils.piper_synth import PiperSynth, VoiceEntry, strip_stress, phone_class
from utils.alignment_check import Wav2Vec2Aligner, boundary_errors, summarize

WORDS = {"es": ["perro", "chancho", "queso", "zapato", "fresa"],
         "fr": ["chapeau", "fromage", "maison", "vache", "tasse"],
         "en": ["cat", "ship", "judge", "fish", "bread"]}
VOICES = {"es": [VoiceEntry("es_AR-daniela-high", "es", "es_AR-daniela-high"), VoiceEntry("es_MX-claude-high", "es", "es_MX-claude-high")],
          "fr": [VoiceEntry("fr_FR-upmc-medium#0", "fr", "fr_FR-upmc-medium", 0), VoiceEntry("fr_FR-upmc-medium#1", "fr", "fr_FR-upmc-medium", 1)],
          "en": [VoiceEntry("en_US-libritts_r-medium#0", "en", "en_US-libritts_r-medium", 0), VoiceEntry("en_US-libritts_r-medium#1", "en", "en_US-libritts_r-medium", 1)]}
synth = PiperSynth(); al = Wav2Vec2Aligner()
items = {"none": [], "espeak": []}; fails = {"none": 0, "espeak": 0}; durs = {"none": [], "espeak": []}
for lang, words in WORDS.items():
    for w in words:
        raw = espeak_phonemes(w, lang)
        units = [strip_stress(u) for u in raw]
        si = next((i for i, u in enumerate(raw) if "ˈ" in u), None)
        # el acento va delante de la vocal: si espeak lo pegó a una consonante, mover a la vocal siguiente
        if si is not None and phone_class(units[si]) != "vocal":
            si = next((j for j in range(si, len(units)) if phone_class(units[j]) == "vocal"), None)
        for v in VOICES[lang]:
            for rep in range(3):
                for mode, idx in (("none", None), ("espeak", si)):
                    r = synth.synth_units(v, units, None, idx)
                    if r.grouped is None:
                        fails[mode] += 1; continue
                    durs[mode].append(len(r.audio) / r.sr * 1000)
                    items[mode].append({"voice": f"{lang}:{v.voice_id}", "unit_id": f"{w}#{rep}", "phonemes": units,
                                        "starts_ms": [s / r.sr * 1000 for _, s, _ in r.grouped.segments], "audio": r.audio, "sr": r.sr})
out = {}
for mode in items:
    rows, sk = boundary_errors(items[mode], al)
    out[mode] = {"fallas_alineacion": fails[mode], "salteadas": len(sk), "dur_palabra_mediana_ms": float(np.median(durs[mode])), "summary": summarize(rows)}
    s = out[mode]["summary"]
    print(mode, "fails", fails[mode], "skip", len(sk), "dur", round(np.median(durs[mode])), "total", s["total"], "sin_ocl", s["sin_oclusivas"])
    for k, x in s["por_voz"].items(): print("   ", k, x)
json.dump({"palabras": WORDS, "repeticiones": 3, "resultado": out}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
