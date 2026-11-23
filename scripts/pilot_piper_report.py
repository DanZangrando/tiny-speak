"""Resume el piloto de Piper: firma acústica por clase de fonema y espectrogramas con límites.

Uso: .venv/bin/python scripts/pilot_piper_report.py OUT_DIR   (el mismo de pilot_piper.py)
"""
import json
import sys
import wave
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = [("es", "chancho"), ("es", "queso"), ("fr", "tasse"), ("fr", "chapeau"), ("en", "ship"), ("en", "judge")]


def load_wav(path):
    with wave.open(str(path)) as f:
        return f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768


def checks(seg):
    """Por voz: fricativas sordas con más cruces por cero que las vocales de su palabra,
    y oclusivas con menos energía que las vocales de su palabra."""
    out = []
    for voice, x in seg.groupby("voice"):
        fric, stop = [], []
        for _, y in x.groupby("word"):
            vowels = y[y["class"] == "vocal"]
            fric += list(y[y["class"] == "fricativa_sorda"].zcr > vowels.zcr.median())
            stop += list(y[y["class"] == "oclusiva"].rms_db < vowels.rms_db.median())
        out.append({"voz": voice, "fricativa_sorda_zcr>vocal": f"{sum(fric)}/{len(fric)}",
                    "oclusiva_rms<vocal": f"{sum(stop)}/{len(stop)}",
                    "dur_min_ms": round(x.dur_ms.min()), "dur_mediana_ms": round(x.dur_ms.median())})
    return pd.DataFrame(out)


def main(out_dir):
    out = Path(out_dir)
    d = pd.DataFrame(json.loads((out / "segments.json").read_text()))
    seg = d[d.source.isin(["espeak", "piper"])]
    table = checks(seg)
    print(table.to_string(index=False))
    medians = (seg[seg["class"].isin(["vocal", "fricativa_sorda", "oclusiva"])]
               .groupby(["voice", "class"])[["dur_ms", "rms_db", "zcr"]].median().round(0))
    print(medians.to_string())
    table.to_csv(out / "checks.csv", index=False)

    voices_by_lang = {lang: ["espeak"] + sorted(v for v in seg[seg.lang == lang].voice.unique() if v != "espeak")
                      for lang in seg.lang.unique()}
    fig, axes = plt.subplots(len(CASES), 3, figsize=(15, 3 * len(CASES)))
    for r, (lang, word) in enumerate(CASES):
        for c, voice in enumerate(voices_by_lang[lang][:3]):
            name = "espeak" if voice == "espeak" else voice.replace("#", "_s")
            sr, audio = load_wav(out / "wav" / f"{lang}_{word}_{name}.wav")
            ax = axes[r, c]
            ax.specgram(audio + 1e-7, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
            ax.set_ylim(0, 8000)
            for _, row in seg[(seg.word == word) & (seg.voice == voice)].iterrows():
                t = row.start_ms / 1000
                ax.axvline(t, color="c", lw=1)
                ax.text(t + 0.005, 7300, row.phoneme, color="w", fontsize=11)
            ax.set_title(f"{word} — {voice}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "spectrograms.png", dpi=80)


if __name__ == "__main__":
    main(sys.argv[1])
