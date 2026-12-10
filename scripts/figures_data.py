"""Figuras de los datos de entrada del experimento (paper §4): cómo se cortan los fonemas de las
palabras, cómo se alinean letras y fonemas, y cuántos ejemplos tiene cada fonema.

No entrena ni cambia nada: lee data/ (las entradas de la corrida, con su huella en el manifiesto)
y los centroides de los jueces de la corrida. Escribe en <corrida>/experiments/datos/:

- segmentacion.png   una palabra por idioma, de una voz de Piper y de un hablante de MSWC:
                     onda, espectrograma de mel (los mismos parámetros que el juez) y los límites
                     de cada fonema. Piper: las duraciones que da la propia síntesis. MSWC: la
                     alineación forzada de wav2vec2 (scripts/align_mswc_phonemes.py).
- recorte.png        cómo se arma un corte de fonema a partir de sus límites: margen de 20 ms a
                     cada lado, duración mínima de 60 ms, silencios inicial y final.
- alineacion.png     alineación letra → {ε, 1, 2 fonemas} (EM; utils/g2p_align.py) de tres
                     palabras por idioma, con la regla de cada letra.
- consistencia.png   para las letras comunes a los tres idiomas, qué fonemas les corresponden en
                     el vocabulario (alineación) y qué parte es su regla.
- inventario.png     ejemplos de entrenamiento por fonema en cada juez (counts de centroids.pt).
- resumen.json       los números de las figuras y de las tablas de §4.

Uso: TINYSPEAK_WORKSPACE=corridas/EXP-002 .venv/bin/python scripts/figures_data.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workspace import experiment_id, records_root, resolve, rules_path  # noqa: E402

LANGS = ("es", "fr", "en")
NAMES = {"es": "Español", "fr": "Francés", "en": "Inglés"}
AUDIO = ROOT / "data" / "audios"
LEX = ROOT / "data" / "lexicon"
SEG_WORDS = {"es": "chico", "fr": "moment", "en": "white"}
ALIGN_WORDS = {"es": ["chico", "queda", "hijos"], "fr": ["moment", "crois", "exemple"], "en": ["take", "white", "nothing"]}
COMMON_LETTERS = ["a", "e", "i", "o", "u", "c", "g", "h", "s", "t"]
SR = 16000
MUDA = "∅"  # letra muda; en los datos es ε, que se confunde con la vocal /ɛ/ del IPA
CLASS_COLORS = {"vocal": "#534AB7", "oclusiva": "#C0392B", "fricativa": "#E08E0B", "nasal": "#1F8A70",
                "liquida": "#2E86C1", "semivocal": "#8E44AD", "africada": "#A04000", "silencio": "#7F8C8D", "otra": "#95A5A6"}


def read_tsv(p):
    with open(p, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def vocab_align(lang):
    return {r["word"]: r for r in read_tsv(LEX / lang / "align.tsv") if r["word_id"]}


def load_wav(path):
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    a, sr = sf.read(path, dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(1)
    if sr != SR:
        a = AF.resample(torch.from_numpy(a), sr, SR).numpy()
    return a


def log_mel(a):
    import torch
    import torchaudio

    m = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_mels=80, n_fft=400, hop_length=160)
    return torch.log(m(torch.from_numpy(a)) + 1e-9).numpy()


# ---------- segmentación ----------
def piper_example(lang, word):
    from training.piper_dataset import MSWC_PREFIX  # noqa: F401

    r = vocab_align(lang)[word]
    wid = r["word_id"]
    rows = [x for x in read_tsv(AUDIO / lang / "phonemes" / "index.tsv") if x["source_sample"].startswith(wid + "/")]
    by_src = defaultdict(list)
    for x in rows:
        by_src[x["source_sample"]].append(x)
    train = [s for s in by_src if any(x["voice_role"] == "train" for x in by_src[s]) and s.endswith("__v00")]
    src = sorted(train)[0]
    cuts = by_src[src]
    segs, sil = [], []
    for x in cuts:
        p = json.loads(x["params"])
        seg = (x["label"], float(p["core_start_ms"]), float(p["core_end_ms"]), float(x["start_ms"]), float(x["end_ms"]), int(p["position"]))
        (sil if x["label"] == "sil" else segs).append(seg)
    segs.sort(key=lambda s: s[5])
    word_rows = [x for x in read_tsv(AUDIO / lang / "words" / "index.tsv") if x["sample_id"] == src]
    wav = AUDIO / lang / "words" / word_rows[0]["file"]
    return {"word": word, "phonemes": r["phonemes"], "voice": src.split("/")[1].split("__")[0], "audio": load_wav(wav),
            "segments": segs, "silences": sil, "params": json.loads(word_rows[0]["params"])}


def mswc_example(lang, word):
    r = vocab_align(lang)[word]
    wid = r["word_id"]
    rows = [x for x in read_tsv(AUDIO / lang / "mswc_phonemes" / "index.tsv") if json.loads(x["params"])["word_id"] == wid]
    by_src = defaultdict(list)
    for x in rows:
        by_src[x["source_sample"]].append(x)
    n_ph = len(r["phonemes"].split())
    full = [s for s, v in by_src.items() if len(v) == n_ph]
    # el clip mejor reconocido: menor PER y, entre esos, mayor probabilidad de alineación
    best = max(full, key=lambda s: (-json.loads(by_src[s][0]["params"])["per"], json.loads(by_src[s][0]["params"])["score"]))
    cuts = sorted(by_src[best], key=lambda x: json.loads(x["params"])["pos"])
    p0 = json.loads(cuts[0]["params"])
    segs = [(x["label"], float(x["start_ms"]), float(x["end_ms"])) for x in cuts]
    wav = (AUDIO / lang / "mswc_phonemes" / cuts[0]["file"]).resolve()
    return {"word": word, "audio": load_wav(wav), "segments": segs, "per": p0["per"], "score": p0["score"],
            "n_clips_word": len(by_src)}


def plot_example(ax_w, ax_s, ex, title, color):
    a = ex["audio"]
    t = np.arange(len(a)) / SR * 1000
    ax_w.plot(t, a, lw=0.5, color="#444")
    ax_w.set_xlim(0, t[-1])
    ax_w.set_yticks([])
    ax_w.set_title(title, fontsize=9.5, loc="left")
    M = log_mel(a)
    ax_s.imshow(M, origin="lower", aspect="auto", cmap="magma", extent=[0, t[-1], 0, 80])
    ax_s.set_yticks([0, 40, 80])
    ax_s.set_yticklabels(["0", "40", "80"], fontsize=7)
    for k, seg in enumerate(ex["segments"]):
        lab, s, e = seg[0], seg[1], seg[2]
        for ax in (ax_w, ax_s):
            ax.axvline(s, color=color, lw=1.0)
            ax.axvline(e, color=color, lw=1.0, ls=":" if k < len(ex["segments"]) - 1 else "-")
        ax_s.text((s + e) / 2, 83, f"/{lab}/", ha="center", va="bottom", fontsize=8.5, color=color, clip_on=False)
    ax_s.set_xlabel("ms", fontsize=8)
    ax_s.tick_params(labelsize=7)


def fig_segmentation(od, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(6, 2, figsize=(12, 10.5), gridspec_kw={"height_ratios": [1, 2.2] * 3})
    for i, lang in enumerate(LANGS):
        w = SEG_WORDS[lang]
        pe, me = piper_example(lang, w), mswc_example(lang, w)
        plot_example(axes[2 * i, 0], axes[2 * i + 1, 0], pe,
                     f"{NAMES[lang]} «{w}» /{pe['phonemes']}/ · Piper, voz {pe['voice']} · límites de la síntesis", "#0F6E56")
        plot_example(axes[2 * i, 1], axes[2 * i + 1, 1], me,
                     f"{NAMES[lang]} «{w}» · MSWC, un hablante · alineación forzada (PER {me['per']:.2f}, score {me['score']:.2f})", "#2E86C1")
        axes[2 * i + 1, 0].set_ylabel("banda de mel", fontsize=8)
        out["segmentacion"][lang] = {"palabra": w, "fonemas": pe["phonemes"], "voz_piper": pe["voice"],
                                     "piper_ms": [[s[0], round(s[1], 1), round(s[2], 1)] for s in pe["segments"]],
                                     "mswc_ms": [[s[0], s[1], s[2]] for s in me["segments"]],
                                     "mswc_per": me["per"], "mswc_score": me["score"]}
        if lang == "es":
            out["_recorte"] = pe
    fig.tight_layout(h_pad=0.6)
    fig.savefig(od / "segmentacion.png", dpi=150)
    plt.close(fig)


def fig_cut(od, ex):
    """Cómo se arma el corte de cada fonema de una palabra de Piper."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    a = ex["audio"]
    t = np.arange(len(a)) / SR * 1000
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(t, a, lw=0.5, color="#555")
    ymax = float(np.abs(a).max()) * 1.05
    n = len(ex["segments"])
    lane = ymax * 2.2 / (n + 2)
    for k, (lab, cs, ce, ws, we, pos) in enumerate(ex["segments"]):
        y0 = -ymax - (k + 1) * lane
        ax.add_patch(Rectangle((ws, y0), we - ws, lane * 0.8, color="#E1F5EE", ec="#0F6E56", lw=0.8))
        ax.add_patch(Rectangle((cs, y0), ce - cs, lane * 0.8, color="#0F6E56", alpha=0.75, lw=0))
        ax.text(we + 4, y0 + lane * 0.4, f"/{lab}/  núcleo {ce - cs:.0f} ms, corte {we - ws:.0f} ms", va="center", fontsize=7.5)
        ax.axvline(cs, color="#0F6E56", lw=0.6, alpha=0.5)
    for lab, cs, ce, ws, we, pos in ex["silences"]:
        y0 = -ymax - (n + 1) * lane
        ax.add_patch(Rectangle((ws, y0), we - ws, lane * 0.8, color="#D5D8DC", ec="#7F8C8D", lw=0.8))
        ax.text((ws + we) / 2, y0 + lane * 0.4, "silencio", ha="center", va="center", fontsize=7.5)
    ax.set_xlim(0, t[-1] + 180)
    ax.set_ylim(-ymax - (n + 2) * lane, ymax)
    ax.set_yticks([])
    ax.set_xlabel("ms")
    ax.set_title(f"«{ex['word']}» (Piper, {ex['voice']}): verde oscuro, el segmento que da la síntesis; verde claro, "
                 "el corte con 20 ms de margen a cada lado", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(od / "recorte.png", dpi=150)
    plt.close(fig)


# ---------- alineación letra → fonemas ----------
def parse_alignment(s):
    out = []
    for pair in s.split("|"):
        g, p = pair.split(":", 1)
        out.append((g, [] if p == "ε" else p.split("+")))
    return out


def fig_alignment(od, out):
    import matplotlib.pyplot as plt

    rules = {l: json.loads(rules_path(l).read_text(encoding="utf8"))["rules"] for l in LANGS}
    fig, axes = plt.subplots(3, 3, figsize=(12, 6.4))
    out["alineacion"] = {}
    for i, lang in enumerate(LANGS):
        va = vocab_align(lang)
        for j, w in enumerate(ALIGN_WORDS[lang]):
            ax = axes[i, j]
            ali = parse_alignment(va[w]["alignment"])
            out["alineacion"].setdefault(lang, {})[w] = va[w]["alignment"]
            n = len(ali)
            xs = np.linspace(0.08, 0.92, n)
            ph_pos = []
            for k, (g, ps) in enumerate(ali):
                rule = rules[lang].get(g, {}).get("phonemes") or []
                ok = list(ps) == list(rule)
                ax.text(xs[k], 0.86, g, ha="center", va="center", fontsize=15, family="DejaVu Sans Mono", fontweight="bold")
                if ps:
                    for q, p in enumerate(ps):
                        x = xs[k] + (q - (len(ps) - 1) / 2) * 0.055
                        ph_pos.append((x, p))
                        ax.annotate("", xy=(x, 0.47), xytext=(xs[k], 0.76),
                                    arrowprops=dict(arrowstyle="-", color="#534AB7", lw=1.3))
                        ax.text(x, 0.38, p, ha="center", va="center", fontsize=13, color="#534AB7")
                else:
                    ax.text(xs[k], 0.55, MUDA, ha="center", va="center", fontsize=12, color="#999")
                rl = "+".join(rule) if rule else MUDA
                ax.text(xs[k], 0.12, rl, ha="center", va="center", fontsize=9.5,
                        color="#0F6E56" if ok else "#C0392B")
            ax.text(0.0, 0.86, "letras", ha="right", va="center", fontsize=7.5, color="#666", transform=ax.transAxes)
            ax.text(0.0, 0.38, "fonemas", ha="right", va="center", fontsize=7.5, color="#666", transform=ax.transAxes)
            ax.text(0.0, 0.12, "regla", ha="right", va="center", fontsize=7.5, color="#666", transform=ax.transAxes)
            ax.set_title(f"{NAMES[lang]} «{w}» /{va[w]['phonemes']}/", fontsize=9.5)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
    fig.tight_layout(w_pad=3)
    fig.savefig(od / "alineacion.png", dpi=150)
    plt.close(fig)


def fig_consistency(od, out):
    import matplotlib.pyplot as plt

    rules = {l: json.loads(rules_path(l).read_text(encoding="utf8"))["rules"] for l in LANGS}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    out["consistencia"] = {}
    for ax, lang in zip(axes, LANGS):
        cnt = defaultdict(Counter)
        for r in read_tsv(LEX / lang / "align.tsv"):
            if not r["word_id"] or r["split"] != "train":
                continue
            for g, ps in parse_alignment(r["alignment"]):
                cnt[g]["+".join(ps) if ps else MUDA] += 1
        res = {}
        for yi, g in enumerate(COMMON_LETTERS):
            tot = sum(cnt[g].values())
            rule = "+".join(rules[lang][g]["phonemes"]) or MUDA
            others = [(c, n) for c, n in cnt[g].most_common() if c != rule]
            parts = [(rule, cnt[g][rule], "#0F6E56")] + [(c, n, col) for (c, n), col in zip(others[:2], ["#E08E0B", "#C0392B"])]
            rest = tot - sum(p[1] for p in parts)
            parts.append(("otros", rest, "#BBB"))
            x = 0
            for lab, n, col in parts:
                w = n / tot if tot else 0
                ax.barh(yi, w, left=x, color=col, edgecolor="white", height=0.75)
                if w > 0.09:
                    ax.text(x + w / 2, yi, lab, ha="center", va="center", fontsize=8, color="white")
                x += w
            res[g] = {"n": tot, "regla": rule, "parte_regla": round(cnt[g][rule] / tot, 3) if tot else None,
                      "otros": {c: n for c, n in cnt[g].most_common(5)}}
        out["consistencia"][lang] = res
        ax.set_yticks(range(len(COMMON_LETTERS)))
        ax.set_yticklabels([f"«{g}»" for g in COMMON_LETTERS], fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("proporción de las apariciones de la letra")
        ax.set_title(NAMES[lang])
    fig.text(0.01, 0.01, "Verde: la regla de la letra (el trozo de fonemas más frecuente, o ∅ = muda si calla más del 50 %). "
             "Naranja y rojo: el segundo y el tercero. Gris: el resto. 800 palabras de entrenamiento.", fontsize=8.5, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(od / "consistencia.png", dpi=150)
    plt.close(fig)


def fig_inventory(od, out):
    import matplotlib.pyplot as plt
    import torch

    from utils.piper_synth import phone_class

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2))
    out["inventario"] = {}
    for ax, lang in zip(axes, LANGS):
        bank = torch.load(resolve(f"runs/judges/phonemes_eq3/{lang}/s0") / "centroids.pt", map_location="cpu", weights_only=False)
        cls, n = bank["classes"], bank["counts"].tolist()
        order = np.argsort(n)[::-1]
        kinds = ["silencio" if cls[i] == "sil" else phone_class(cls[i]) for i in order]
        ax.bar(range(len(order)), [n[i] for i in order], color=[CLASS_COLORS.get(k, "#999") for k in kinds])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([cls[i] for i in order], fontsize=9)
        ax.set_ylabel("cortes de entrenamiento")
        ax.set_title(f"{NAMES[lang]}: {len(cls)} clases, {sum(n):,} cortes".replace(",", " "), fontsize=10, loc="left")
        ax.ticklabel_format(axis="y", style="plain")
        out["inventario"][lang] = {cls[i]: int(n[i]) for i in order}
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS.values()]
    axes[0].legend(handles, list(CLASS_COLORS), ncol=5, fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(od / "inventario.png", dpi=150)
    plt.close(fig)


def summary_numbers(out):
    """Números de §4: validación de los límites de Piper y filtro de MSWC."""
    out["validacion_piper"], out["mswc"] = {}, {}
    for lang in LANGS:
        rep = json.loads((AUDIO / lang / "report.json").read_text())
        out["validacion_piper"][lang] = rep["validacion"]["summary"]["total"]
        mrep = sorted((AUDIO / lang / "mswc_phonemes").glob("report_*.json"))[-1]
        m = json.loads(mrep.read_text())
        out["mswc"][lang] = {"clips": m["n_clips"], "pasan": m["stats"]["clips_ok"], "cortes": m["n_cuts"],
                             "max_per": m["max_per"], "per_mediana": m["per"]["p50"], "modelo": m["aligner"]["model"]}
        idx = read_tsv(AUDIO / lang / "mswc_phonemes" / "index.tsv")
        d = np.array([float(x["end_ms"]) - float(x["start_ms"]) for x in idx])
        out["mswc"][lang]["duracion_corte_ms"] = {"p10": float(np.percentile(d, 10)), "mediana": float(np.median(d)),
                                                  "p90": float(np.percentile(d, 90)), "menos_de_40ms": float((d < 40).mean())}
        pidx = [x for x in read_tsv(AUDIO / lang / "phonemes" / "index.tsv") if x["label"] != "sil"]
        pd_ = np.array([float(json.loads(x["params"])["core_end_ms"]) - float(json.loads(x["params"])["core_start_ms"]) for x in pidx])
        out["validacion_piper"][lang]["duracion_nucleo_ms"] = {"p10": float(np.percentile(pd_, 10)), "mediana": float(np.median(pd_)),
                                                                "p90": float(np.percentile(pd_, 90))}


def main():
    import matplotlib

    matplotlib.use("Agg")
    from utils.provenance import git_info

    od = records_root() / "datos"
    od.mkdir(parents=True, exist_ok=True)
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "scripts/figures_data.py",
           "commit": git_info(ROOT)["commit"], "experiment": experiment_id(), "segmentacion": {}}
    fig_segmentation(od, out)
    fig_cut(od, out.pop("_recorte"))
    fig_alignment(od, out)
    fig_consistency(od, out)
    fig_inventory(od, out)
    summary_numbers(out)
    (od / "resumen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("mswc", "validacion_piper")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
