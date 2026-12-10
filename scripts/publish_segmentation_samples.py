"""Muestras para revisar la segmentación en fonemas sin data/ (paper §4.4; app: Datos › Segmentación).

data/ pesa decenas de GB y no va al repositorio. Esto elige, por idioma, un grupo chico de palabras
de entrenamiento y guarda, para cada una, el audio entero con los límites de cada fonema:
- 4 voces de Piper (las 2 de entrenamiento y las 2 reservadas para prueba), variación v00, con los
  límites que da la síntesis;
- 2 clips de MSWC (hablantes reales) con los límites de la alineación forzada: el de menor PER y
  uno al azar entre los que pasaron el filtro, para que se vea también un caso típico.
Además: la alineación letra → fonemas, la lectura por regla y su distancia de reparación.

Los audios van a 16 kHz, mono, 16 bits: la tasa con la que los oye el juez. La app dibuja el
espectrograma de mel en el navegador (80 bandas, 25 ms / 10 ms, como el juez) y reproduce cada
fonema con el mismo margen de 20 ms y mínimo de 60 ms con que se arma el corte de entrenamiento.

Salida (versionada): web/public/muestras/segmentacion/{indice.json, <lang>/<archivo>.wav}
Uso: .venv/bin/python scripts/publish_segmentation_samples.py [--por-idioma 40]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LANGS = ("es", "fr", "en")
AUDIO = ROOT / "data" / "audios"
LEX = ROOT / "data" / "lexicon"
OUT = ROOT / "web" / "public" / "muestras" / "segmentacion"
SR = 16000
# Las palabras de las figuras del paper van siempre, para poder escucharlas
FIXED = {"es": ["chico", "queda", "hijos"], "fr": ["moment", "crois", "exemple"], "en": ["take", "white", "nothing"]}


def read_tsv(p):
    with open(p, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1]


def load16(path):
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    a, sr = sf.read(path, dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(1)
    if sr != SR:
        a = AF.resample(torch.from_numpy(a), sr, SR).numpy()
    return a


def write16(path, a):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(a, -1, 1), SR, subtype="PCM_16")


def lang_samples(lang, n_words, rng, tmp):
    rules = json.loads((LEX / lang / "letter_rules.json").read_text(encoding="utf8"))["rules"]
    align = {r["word_id"]: r for r in read_tsv(LEX / lang / "align.tsv") if r["word_id"]}
    vocab = {r["word_id"]: r for r in read_tsv(LEX / lang / "vocab.tsv")}
    # Piper: cortes por audio de palabra (source_sample = wid/voz__vNN)
    piper = defaultdict(list)
    roles = {}
    for x in read_tsv(AUDIO / lang / "phonemes" / "index.tsv"):
        if x["source_sample"].endswith("__v00"):
            piper[x["source_sample"]].append(x)
            roles[x["voice_id"]] = x["voice_role"]
    words_idx = {x["sample_id"]: x for x in read_tsv(AUDIO / lang / "words" / "index.tsv")}
    mswc = defaultdict(lambda: defaultdict(list))
    for x in read_tsv(AUDIO / lang / "mswc_phonemes" / "index.tsv"):
        mswc[json.loads(x["params"])["word_id"]][x["source_sample"]].append(x)
    voices = sorted(roles, key=lambda v: (roles[v] != "train", v))
    by_word = defaultdict(dict)  # palabra → voz (voice_id del índice) → (source_sample, cortes)
    for src, rows in piper.items():
        by_word[src.split("/")[0]][rows[0]["voice_id"]] = (src, rows)

    def complete(wid):
        n = len(vocab[wid]["phonemes"].split())
        full_mswc = [s for s, r in mswc[wid].items() if len(r) == n]
        return all(v in by_word[wid] for v in voices) and len(full_mswc) >= 2

    eligible = [w for w in by_word if vocab[w]["split"] == "train" and w in align and complete(w)]
    fixed = [w for w in eligible if vocab[w]["word"] in FIXED[lang]]
    # el resto, estratificado por cantidad de fonemas (de 2 a 8 o más)
    bins = defaultdict(list)
    for w in eligible:
        if w not in fixed:
            bins[min(len(vocab[w]["phonemes"].split()), 8)].append(w)
    chosen = list(fixed)
    order = sorted(bins)
    while len(chosen) < n_words and any(bins.values()):
        for b in order:
            if bins[b] and len(chosen) < n_words:
                chosen.append(bins[b].pop(int(rng.integers(len(bins[b])))))
    out = []
    for wid in chosen:
        v = vocab[wid]
        phs = v["phonemes"].split()
        ali = []
        for pair in align[wid]["alignment"].split("|"):
            g, p = pair.split(":", 1)
            ali.append({"letra": g, "fonemas": [] if p == "ε" else p.split("+"),
                        "regla": rules.get(g, {}).get("phonemes") or []})
        rule_read = [p for a in ali for p in a["regla"]]
        samples = []
        for voice in voices:
            src, rows = by_word[wid][voice]
            wrow = words_idx[src]
            a = load16(AUDIO / lang / "words" / wrow["file"])
            segs = []
            for x in sorted((r for r in rows if r["label"] != "sil"), key=lambda r: json.loads(r["params"])["position"]):
                p = json.loads(x["params"])
                segs.append({"fonema": x["label"], "inicio_ms": round(float(p["core_start_ms"]), 1), "fin_ms": round(float(p["core_end_ms"]), 1)})
            fname = f"{wid}__{src.split('/')[1].replace('__v00', '')}.wav"
            write16(tmp / lang / fname, a)
            prm = json.loads(wrow["params"])
            samples.append({"archivo": f"{lang}/{fname}", "fuente": "Piper", "voz": voice, "rol": roles[voice],
                            "limites": "síntesis", "duracion_ms": round(len(a) / SR * 1000, 1), "segmentos": segs,
                            "variacion": {k: prm[k] for k in ("length_scale", "noise_scale", "noise_w_scale") if k in prm}})
        full = {s: r for s, r in mswc[wid].items() if len(r) == len(phs)}
        per = {s: json.loads(r[0]["params"])["per"] for s, r in full.items()}
        score = {s: json.loads(r[0]["params"])["score"] for s, r in full.items()}
        best = max(full, key=lambda s: (-per[s], score[s]))
        rest = [s for s in full if s != best]
        picks = [("mejor reconocido", best), ("al azar", rest[int(rng.integers(len(rest)))])]
        for why, s in picks:
            rows = sorted(full[s], key=lambda r: json.loads(r["params"])["pos"])
            a = load16((AUDIO / lang / "mswc_phonemes" / rows[0]["file"]).resolve())
            segs = [{"fonema": r["label"], "inicio_ms": float(r["start_ms"]), "fin_ms": float(r["end_ms"])} for r in rows]
            fname = f"{wid}__mswc_{s.split('/')[-1].replace('mswc_', '')}.wav"
            write16(tmp / lang / fname, a)
            samples.append({"archivo": f"{lang}/{fname}", "fuente": "MSWC", "voz": "hablante de MSWC", "rol": rows[0]["voice_role"],
                            "limites": "alineación forzada", "eleccion": why, "per": per[s], "score": score[s],
                            "duracion_ms": round(len(a) / SR * 1000, 1), "segmentos": segs})
        out.append({"word_id": wid, "palabra": v["word"], "fonemas": phs, "alineacion": ali,
                    "lectura_por_regla": rule_read, "distancia_reparacion": edit(rule_read, phs), "muestras": samples})
    return out, voices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-idioma", type=int, default=40)
    args = ap.parse_args()
    from utils.provenance import git_info

    rng = np.random.default_rng(0)
    tmp = OUT.with_name(OUT.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    idx = {"creado": datetime.now().isoformat(timespec="seconds"), "script": "scripts/publish_segmentation_samples.py",
           "commit": git_info(ROOT)["commit"], "tasa_hz": SR,
           "corte": {"margen_ms": 20, "minimo_ms": 60, "nota": "como training/piper_dataset.slice_cut"},
           "espectrograma": {"n_mels": 80, "ventana_ms": 25, "paso_ms": 10, "nota": "como el juez (models/tiny_ears.py)"},
           "criterio": f"{args.por_idioma} palabras de entrenamiento por idioma con las 4 voces de Piper y al menos 2 clips de MSWC "
                       "completos; las de las figuras del paper y el resto al azar, parejo por cantidad de fonemas",
           "idiomas": {}}
    for lang in LANGS:
        words, voices = lang_samples(lang, args.por_idioma, rng, tmp)
        idx["idiomas"][lang] = {"voces_piper": voices, "palabras": words}
        print(lang, len(words), "palabras", sum(len(w["muestras"]) for w in words), "audios", flush=True)
    (tmp / "indice.json").write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf8")
    if OUT.exists():
        shutil.rmtree(OUT)
    tmp.rename(OUT)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"→ {OUT.relative_to(ROOT)}: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
