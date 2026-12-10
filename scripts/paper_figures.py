"""Las figuras del paper, con un estilo común (utils/figstyle.py).

No calcula ninguna cifra nueva: dibuja lo que ya dejaron la corrida y los análisis posteriores
(transparency/, estadistica/, latent/, autoencoder/, los datos de data/ y los centroides de los
jueces). La única excepción es la proyección de 2 dimensiones del autoencoder, que no se guardó:
se vuelve a entrenar con la misma receta y semilla sobre las imágenes auditivas en caché
(es una ilustración; las medidas de §7.8 son las del código de 8 dimensiones).

Escribe SVG (vectorial, para el paper) y PNG (para la app) en <corrida>/experiments/figuras/.

Uso: TINYSPEAK_WORKSPACE=corridas/EXP-002 .venv/bin/python scripts/paper_figures.py [nombre ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils import figstyle as S  # noqa: E402
from workspace import records_root, resolve, rules_path, runs_root  # noqa: E402

LANGS = ("es", "fr", "en")
OUT = None


def rec(*p):
    return json.loads((records_root().joinpath(*p)).read_text())


def comma(v, nd=1):
    s = f"{v:.{nd}f}".replace(".", ",")
    return s.replace("-", "−")


def pct_axis(ax, axis="y", nd=0):
    from matplotlib.ticker import FuncFormatter

    f = FuncFormatter(lambda v, _: f"{v * 100:.{nd}f}".replace(".", ",") + " %")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def halo(t, w=2.6):
    import matplotlib.patheffects as pe

    t.set_path_effects([pe.withStroke(linewidth=w, foreground=S.SURFACE)])
    return t


# ---------------------------------------------------------------- resultado principal
def fig_resultado():
    import matplotlib.pyplot as plt

    T = rec("transparency", "summary.json")
    E = rec("estadistica", "summary.json")["efecto_ortografico_pruebas"]["contrastes"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.32})
    offs = {"oraculo": -0.24, "regla": 0.0, "lectura": 0.24}
    rng = np.random.default_rng(0)
    for i, l in enumerate(LANGS):
        for c, dx in offs.items():
            v = np.array(T["accuracy"][c][l]["values"])
            x = i + dx
            a1.scatter(x + rng.uniform(-0.045, 0.045, len(v)), v, s=11, color=S.COND[c], alpha=0.45, lw=0, zorder=2)
            a1.plot([x - 0.08, x + 0.08], [v.mean()] * 2, color=S.COND[c], lw=3, solid_capstyle="round", zorder=3)
    for c in offs:  # etiquetas directas a la derecha del último grupo
        v = np.mean(T["accuracy"][c]["en"]["values"])
        S.label(a1, 2 + offs[c] + 0.13, v, f"{S.COND_NAME[c]} {comma(v * 100)} %", color=S.INK2, size=7.6)
    a1.set_xticks(range(3))
    a1.set_xticklabels([S.LANG_NAME[l] for l in LANGS], fontsize=9.5, color=S.INK)
    a1.set_xlim(-0.5, 2.95)
    a1.set_ylim(0.76, 0.985)
    from matplotlib.ticker import MultipleLocator

    a1.yaxis.set_major_locator(MultipleLocator(0.05))
    pct_axis(a1)
    a1.set_title("Exactitud en 200 palabras nunca leídas")
    S.subtitle(a1, "cada punto, una semilla; la raya, la media de 5")
    S.key(a1, [(S.COND_NAME[c], S.COND[c]) for c in offs], loc="lower left", ncol=3, bbox_to_anchor=(0, -0.01))

    rows = [("es", "Español"), ("fr", "Francés"), ("en", "Inglés")]
    for k, (l, name) in enumerate(rows):
        e = T["effect"][l]
        v, lo, hi = e["lectura_menos_oraculo"] * 100, e["ci95"][0] * 100, e["ci95"][1] * 100
        y = 2 - k
        a2.plot([lo, hi], [y, y], color=S.LANG[l], lw=6, alpha=0.28, solid_capstyle="round")
        S.dot(a2, v, y, S.LANG[l], s=70, z=4)
        p = E[l]["p_holm"]
        ptxt = "p_Holm < 0,001" if p < 0.001 else f"p_Holm = {comma(p, 2)}"
        S.label(a2, -17.4, y + 0.22, name, color=S.INK, size=9, weight="bold", ha="left")
        S.label(a2, -17.4, y - 0.2, f"{comma(v)} pts [{comma(lo)}; {comma(hi)}] · {ptxt}", color=S.INK2, size=7.4, ha="left")
    a2.axvline(0, color=S.MUTED, lw=1)
    a2.text(0.3, 2.62, "sin efecto", fontsize=7.4, color=S.MUTED, ha="left")
    a2.set_xlim(-17.6, 2.8)
    a2.set_ylim(-0.55, 2.85)
    a2.set_yticks([])
    a2.grid(axis="x")
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("lectura − oráculo (puntos)")
    a2.set_title("Efecto ortográfico")
    S.subtitle(a2, "IC 95 % por bootstrap jerárquico (semillas y palabras)")
    S.save(fig, OUT / "resultado")
    plt.close(fig)


# ---------------------------------------------------------------- curvas
def fig_curvas():
    import matplotlib.pyplot as plt

    T = rec("transparency", "summary.json")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, l in zip(axes, LANGS):
        crit = T["epochs_to_criterion"][l]["criterion_val_judge_acc"]
        ends = {}
        for c in ("oraculo", "regla", "lectura"):
            curves = []
            for d in sorted((records_root() / "reader" / c / l).glob("s*")):
                h = [json.loads(x)["val_judge_acc"] for x in (d / "history.jsonl").read_text().splitlines() if x.strip()]
                curves.append(h)
            n = min(map(len, curves))
            M = np.array([x[:n] for x in curves])
            ep = np.arange(1, n + 1)
            ax.fill_between(ep, M.mean(0) - M.std(0), M.mean(0) + M.std(0), color=S.COND[c], alpha=0.13, lw=0)
            ax.plot(ep, M.mean(0), color=S.COND[c], lw=1.8)
            ends[c] = M.mean(0)[-10:].mean()
        ax.axhline(crit, color=S.INK2, lw=0.8, ls=(0, (2, 2)))
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 150])
        ax.set_xticklabels(["1", "10", "100", ""])
        ax.set_xlim(1, 150)
        ax.set_ylim(0.3, 1.0)
        ax.set_title(S.LANG_NAME[l])
        ax.set_xlabel("época (escala logarítmica)")
        if l == LANGS[-1]:  # etiquetas directas sólo donde hay lugar, a la derecha del último panel
            last = -1
            for c, v in sorted(ends.items(), key=lambda kv: kv[1]):
                yy = max(v, last + 0.045)
                last = yy
                S.label(ax, 175, yy, S.COND_NAME[c], color=S.INK2, size=7.8, ha="left")
        ax.text(1.15, crit + 0.012, "criterio", fontsize=7.2, color=S.INK2)
    pct_axis(axes[0])
    axes[0].set_ylabel("exactitud en validación")
    S.key(fig, [(S.COND_NAME[c], S.COND[c]) for c in ("oraculo", "regla", "lectura")], loc="upper right",
          bbox_to_anchor=(0.9, 1.06))
    S.save(fig, OUT / "curvas")
    plt.close(fig)


# ---------------------------------------------------------------- por palabra
def fig_por_palabra():
    import matplotlib.pyplot as plt

    T = rec("transparency", "summary.json")["per_word"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for l in LANGS:
        d, a, n = np.array(T[l]["distance"]), np.array(T[l]["accuracy"]), np.array(T[l]["n_words"])
        keep = n >= 3
        ax.plot(d[keep], a[keep], color=S.LANG[l], lw=1.6, alpha=0.9)
        ax.scatter(d[keep], a[keep], s=12 + 5 * np.sqrt(n[keep]) ** 1.6, color=S.LANG[l], edgecolor=S.SURFACE, lw=1.1, zorder=3)
        S.label(ax, d[keep][-1] + 0.25, a[keep][-1], S.LANG_NAME[l], color=S.INK2, size=8)
    ax.set_xlabel("distancia de reparación (ediciones entre la lectura por regla y la palabra real)")
    pct_axis(ax)
    ax.set_ylim(0.65, 1.03)
    ax.set_title("Acierto por palabra según cuánto hay que reparar")
    S.subtitle(ax, "lectura, promedio de 5 semillas; el tamaño del punto es la cantidad de palabras (≥ 3)")
    S.save(fig, OUT / "por_palabra")
    plt.close(fig)


# ---------------------------------------------------------------- latentes
def fig_latent_fonemas():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.06})
    for ax, l in zip(axes, LANGS):
        P = rec("latent", f"{l}.json")["phonemes"]
        xy = np.array(P["pca"])
        cl = [S.fold_class(b) for b in P["broad"]]
        S.clean_xy(ax)
        for (x, y), c, ph in zip(xy, cl, P["classes"]):
            S.dot(ax, x, y, S.CLASS[c], s=58)
            halo(ax.text(x, y, " " + ph, fontsize=8.5, color=S.INK, va="center", ha="left", zorder=5))
        v = P["pca_variance"]
        ax.set_title(f"{S.LANG_NAME[l]}")
        S.subtitle(ax, f"{len(xy)} fonemas · CP1 {comma(v[0] * 100, 0)} % · CP2 {comma(v[1] * 100, 0)} % de la varianza")
        ax.margins(0.12)
    S.key(fig, [(c, S.CLASS[c]) for c in S.CLASS_ORDER[:5]], loc="lower center", bbox_to_anchor=(0.5, -0.06))
    S.save(fig, OUT / "latent_fonemas")
    plt.close(fig)


def class_centroid_labels(ax, xy, labels, order, size=8):
    for c in order:
        m = np.array([x == c for x in labels])
        if m.sum() < 10:
            continue
        cx, cy = np.median(xy[m, 0]), np.median(xy[m, 1])
        halo(ax.text(cx, cy, c, fontsize=size, fontweight="bold", color=S.INK, ha="center", va="center", zorder=6), 3)


def fig_latent_palabras():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.06})
    for ax, l in zip(axes, LANGS):
        W = rec("latent", f"{l}.json")["words"]["words"]
        xy = np.array([w["tsne"] for w in W])
        cl = [S.fold_class(w["onset_class"]) for w in W]
        S.clean_xy(ax)
        ax.scatter(xy[:, 0], xy[:, 1], s=7, c=[S.CLASS[c] for c in cl], lw=0, alpha=0.85, rasterized=True)
        ax.set_title(S.LANG_NAME[l])
        S.subtitle(ax, "1200 palabras · t-SNE · color: clase del primer fonema")
    S.key(fig, [(c, S.CLASS[c]) for c in S.CLASS_ORDER[:5]], loc="lower center", bbox_to_anchor=(0.5, -0.06))
    S.save(fig, OUT / "latent_palabras")
    plt.close(fig)


# ---------------------------------------------------------------- autoencoder
def ae_codes(lang, judge):
    cache = runs_root() / "autoencoder" / f"codigo2d_{lang}_{judge}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    import analyze_autoencoder as A

    d = A.extract(lang, judge)
    x, y, voice = d["emb"], d["label"], d["voice"].astype(str)
    rng = np.random.default_rng(0)
    if judge == "phonemes":
        sel = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:A.PER_CLASS_PHON] for c in np.unique(y)])
        x, y, voice = x[sel], y[sel], voice[sel]
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    z2, info, _ = A.train_ae(xs, 2)
    out = {"z": z2, "label": y, "voice": voice, "classes": d["classes"], "r2": np.array(info["r2_val"])}
    np.savez_compressed(cache, **out)
    return out


def fig_autoencoder(judge):
    import csv

    import matplotlib.pyplot as plt

    from utils.phon_features import broad_class

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2), gridspec_kw={"wspace": 0.06, "hspace": 0.32})
    rng = np.random.default_rng(1)
    for j, l in enumerate(LANGS):
        D = ae_codes(l, judge)
        z, y, voice, classes = D["z"], D["label"], D["voice"], list(D["classes"])
        names = np.array(classes)[y]
        if judge == "phonemes":
            cl = [S.fold_class("sil" if c == "sil" else broad_class(c)) for c in names]
        else:
            with (ROOT / "data" / "lexicon" / l / "vocab.tsv").open(encoding="utf8", newline="") as fh:
                seqs = {r["word_id"]: r["phonemes"].split() for r in csv.DictReader(fh, delimiter="\t")}
            cl = [S.fold_class(broad_class(seqs[c][0])) for c in names]
        src = np.where(np.char.startswith(voice.astype(str), "mswc:"), "MSWC", "Piper")
        idx = rng.permutation(len(z))[:9000]
        zz, cc, ss = z[idx], np.array(cl)[idx], src[idx]
        for i, (lab, colors, order) in enumerate([(cc, S.CLASS, S.CLASS_ORDER), (ss, S.SOURCE, ["Piper", "MSWC"])]):
            ax = axes[i, j]
            S.clean_xy(ax)
            ax.scatter(zz[:, 0], zz[:, 1], s=2.2, c=[colors[v] for v in lab], lw=0, alpha=0.5, rasterized=True)
            if i == 0:
                ax.set_title(S.LANG_NAME[l])
                S.subtitle(ax, "color: clase del fonema" if judge == "phonemes" else "color: clase del primer fonema")
            else:
                S.subtitle(ax, "color: fuente del audio")
    S.key(fig, [(c, S.CLASS[c]) for c in S.CLASS_ORDER], loc="center", bbox_to_anchor=(0.5, 0.505))
    fig.add_artist(S.key(fig, [("Piper (sintética)", S.SOURCE["Piper"]), ("MSWC (hablantes reales)", S.SOURCE["MSWC"])],
                         loc="center", bbox_to_anchor=(0.5, 0.06)))
    S.save(fig, OUT / f"autoencoder_{'fonemas' if judge == 'phonemes' else 'palabras'}")
    plt.close(fig)


# ---------------------------------------------------------------- datos de entrada
def spectro_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("ts", ["#14112b", "#2b2470", "#6250d6", "#c26bb8", "#f2a385", "#fff3e0"])


def chip(ax, x, y, text, fc=S.SURFACE, ec=S.GRID, color=S.INK, size=8.5, **kw):
    return ax.text(x, y, text, fontsize=size, color=color, ha="center", va="center", zorder=7,
                   bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.5", fc=fc, ec=ec, lw=0.7), **kw)


def fig_segmentacion():
    import matplotlib.pyplot as plt

    import figures_data as F

    fig = plt.figure(figsize=(10.5, 10.2))
    gs = fig.add_gridspec(9, 2, height_ratios=[0.5, 2.1, 0.55] * 3, hspace=0.12, wspace=0.07)
    cmap = spectro_cmap()
    for i, l in enumerate(LANGS):
        w = F.SEG_WORDS[l]
        exs = [(F.piper_example(l, w), "Piper", "límites de la síntesis"), (F.mswc_example(l, w), "MSWC", "alineación forzada")]
        for j, (ex, src, how) in enumerate(exs):
            aw = fig.add_subplot(gs[3 * i, j])
            asx = fig.add_subplot(gs[3 * i + 1, j], sharex=aw)
            a = ex["audio"]
            t = np.arange(len(a)) / F.SR * 1000
            env = np.abs(a)
            k = max(1, len(a) // 900)
            e = env[: len(env) // k * k].reshape(-1, k).max(1)
            te = t[: len(env) // k * k].reshape(-1, k).mean(1)
            aw.fill_between(te, -e, e, color=S.MUTED, lw=0)
            aw.set_axis_off()
            M = F.log_mel(a)
            asx.imshow(M, origin="lower", aspect="auto", cmap=cmap, extent=[0, t[-1], 0, 80], rasterized=True)
            asx.grid(False)
            for sp in asx.spines.values():
                sp.set_visible(False)
            asx.set_yticks([] if j else [0, 40, 80])
            asx.tick_params(labelsize=7)
            for seg in ex["segments"]:
                lab, s, e2 = seg[0], seg[1], seg[2]
                for ax in (asx, aw):
                    ax.axvline(s, color="white" if ax is asx else S.INK2, lw=0.9, alpha=0.9)
                    ax.axvline(e2, color="white" if ax is asx else S.INK2, lw=0.9, alpha=0.9)
                chip(asx, (s + e2) / 2, 72, f"/{lab}/", size=8.2)
            title = f"{S.LANG_NAME[l]} «{w}» · {src}"
            extra = (f"voz {ex['voice']} · {how}" if src == "Piper" else
                     f"un hablante real · {how} · PER {comma(ex['per'], 2)}")
            aw.set_title(title, fontsize=9.5, loc="left", pad=2)
            aw.annotate(extra, xy=(1, 1), xycoords="axes fraction", ha="right", va="bottom", fontsize=7.4, color=S.INK2,
                        xytext=(0, 3), textcoords="offset points")
            asx.set_xlabel("ms", fontsize=7.5, labelpad=1)
            if j == 0:
                asx.set_ylabel("banda de mel", fontsize=7.5)
    S.save(fig, OUT / "segmentacion")
    plt.close(fig)


def fig_recorte():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    import figures_data as F

    ex = F.piper_example("es", "chico")
    a = ex["audio"]
    t = np.arange(len(a)) / F.SR * 1000
    fig, ax = plt.subplots(figsize=(10, 3.4))
    k = max(1, len(a) // 1200)
    e = np.abs(a)[: len(a) // k * k].reshape(-1, k).max(1)
    te = t[: len(a) // k * k].reshape(-1, k).mean(1)
    top = 1.0
    ax.fill_between(te, top + 0.0, top + 0.9 * e / e.max(), color=S.MUTED, lw=0)
    ax.fill_between(te, top - 0.9 * e / e.max(), top, color=S.MUTED, lw=0)
    segs = ex["segments"]
    for kk, (lab, cs, ce, ws, we, pos) in enumerate(segs):
        y = -0.25 - kk * 0.42
        ax.add_patch(FancyBboxPatch((ws, y - 0.13), we - ws, 0.26, boxstyle="round,pad=0,rounding_size=6",
                                    fc="#e7e3fb", ec="none", mutation_aspect=0.02))
        ax.add_patch(FancyBboxPatch((cs, y - 0.13), ce - cs, 0.26, boxstyle="round,pad=0,rounding_size=6",
                                    fc=S.VIOLET, ec="none", mutation_aspect=0.02))
        ax.text(ws - 8, y, f"/{lab}/", ha="right", va="center", fontsize=9.5, color=S.INK, fontweight="bold")
        ax.text(we + 8, y, f"núcleo {ce - cs:.0f} ms · corte {we - ws:.0f} ms", ha="left", va="center", fontsize=7.6, color=S.INK2)
        ax.plot([cs, cs], [y + 0.13, top - 0.95], color=S.VIOLET, lw=0.7, alpha=0.35)
    y = -0.25 - len(segs) * 0.42
    for lab, cs, ce, ws, we, pos in ex["silences"]:
        ax.add_patch(FancyBboxPatch((ws, y - 0.13), we - ws, 0.26, boxstyle="round,pad=0,rounding_size=6",
                                    fc="#e4e3de", ec="none", mutation_aspect=0.02))
        ax.text((ws + we) / 2, y, "silencio", ha="center", va="center", fontsize=7.6, color=S.INK2)
    ax.set_xlim(-60, t[-1] + 230)
    ax.set_ylim(y - 0.35, top + 1.0)
    ax.set_yticks([])
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ms")
    ax.set_title(f"Cómo se arma cada corte: «chico», voz {ex['voice']}")
    S.subtitle(ax, "violeta: el segmento que da la síntesis · violeta claro: el corte, con 20 ms de margen a cada lado")
    S.save(fig, OUT / "recorte")
    plt.close(fig)


def fig_alineacion():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, PathPatch
    from matplotlib.path import Path as MPath

    import figures_data as F

    rules = {l: json.loads(rules_path(l).read_text(encoding="utf8"))["rules"] for l in LANGS}
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 6.6), gridspec_kw={"wspace": 0.08, "hspace": 0.35})
    for i, l in enumerate(LANGS):
        va = F.vocab_align(l)
        for j, w in enumerate(F.ALIGN_WORDS[l]):
            ax = axes[i, j]
            ax.set_axis_off()
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ali = F.parse_alignment(va[w]["alignment"])
            n = len(ali)
            xs = np.linspace(0.22, 0.94, n) if n > 1 else [0.5]
            wbox = min(0.1, 0.75 / n)
            for k, (g, ps) in enumerate(ali):
                x = xs[k]
                ax.add_patch(FancyBboxPatch((x - wbox / 2, 0.73), wbox, 0.17, boxstyle="round,pad=0,rounding_size=0.025",
                                            fc=S.WASH, ec="none"))
                ax.text(x, 0.815, g, ha="center", va="center", fontsize=14, fontweight="bold", color=S.INK)
                rule = rules[l].get(g, {}).get("phonemes") or []
                ok = list(ps) == list(rule)
                if ps:
                    for q, p in enumerate(ps):
                        px = x + (q - (len(ps) - 1) / 2) * 0.06
                        verts = [(x, 0.72), (x, 0.6), (px, 0.56), (px, 0.47)]
                        ax.add_patch(PathPatch(MPath(verts, [1, 4, 4, 4]), fc="none", ec=S.VIOLET, lw=1.4))
                        ax.text(px, 0.40, p, ha="center", va="center", fontsize=12.5, color=S.VIOLET)
                else:
                    ax.text(x, 0.47, "∅", ha="center", va="center", fontsize=11, color=S.MUTED)
                rl = "+".join(rule) if rule else "∅"
                chip(ax, x, 0.13, rl, fc="#e3f4ec" if ok else "#fbe4e3", ec="none", size=8.5)
                ax.text(x + 0.035, 0.2, "✓" if ok else "✗", fontsize=6.5, color=S.GREEN if ok else S.RED, ha="left")
            ax.text(0.0, 0.815, "letras", ha="left", va="center", fontsize=7, color=S.INK2)
            ax.text(0.0, 0.40, "fonemas", ha="left", va="center", fontsize=7, color=S.INK2)
            ax.text(0.0, 0.13, "regla", ha="left", va="center", fontsize=7, color=S.INK2)
            ax.set_title(f"{S.LANG_NAME[l]} «{w}»  /{va[w]['phonemes']}/", fontsize=9.5)
    S.save(fig, OUT / "alineacion")
    plt.close(fig)


def fig_consistencia():
    from collections import Counter, defaultdict

    import matplotlib.pyplot as plt

    import figures_data as F

    rules = {l: json.loads(rules_path(l).read_text(encoding="utf8"))["rules"] for l in LANGS}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), sharey=True, gridspec_kw={"wspace": 0.12})
    cols = [S.VIOLET, S.YELLOW, S.MAGENTA, "#d6d5cf"]
    for ax, l in zip(axes, LANGS):
        cnt = defaultdict(Counter)
        for r in F.read_tsv(F.LEX / l / "align.tsv"):
            if r["word_id"] and r["split"] == "train":
                for g, ps in F.parse_alignment(r["alignment"]):
                    cnt[g]["+".join(ps) if ps else "∅"] += 1
        for yi, g in enumerate(F.COMMON_LETTERS):
            tot = sum(cnt[g].values())
            rule = "+".join(rules[l][g]["phonemes"]) or "∅"
            others = [(c, n) for c, n in cnt[g].most_common() if c != rule][:2]
            parts = [(rule, cnt[g][rule])] + others
            parts.append(("otros", tot - sum(n for _, n in parts)))
            x = 0
            for (lab, n), col in zip(parts, cols):
                w = n / tot
                if w <= 0:
                    continue
                ax.barh(yi, w, left=x, color=col, height=0.62, edgecolor=S.SURFACE, linewidth=1.5)
                if w > 0.085:
                    ax.text(x + w / 2, yi, lab, ha="center", va="center", fontsize=8,
                            color="white" if col in (S.VIOLET,) else S.INK)
                x += w
        ax.set_yticks(range(len(F.COMMON_LETTERS)))
        ax.set_yticklabels([f"«{g}»" for g in F.COMMON_LETTERS], fontsize=9.5, color=S.INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x")
        pct_axis(ax, "x")
        ax.set_title(S.LANG_NAME[l])
    S.key(fig, [("la regla de la letra", cols[0]), ("2.º sonido", cols[1]), ("3.º", cols[2]), ("otros", cols[3])],
          loc="lower center", bbox_to_anchor=(0.5, -0.07))
    S.save(fig, OUT / "consistencia")
    plt.close(fig)


def fig_inventario():
    import matplotlib.pyplot as plt
    import torch

    from utils.piper_synth import phone_class

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.4), gridspec_kw={"hspace": 0.55})
    for ax, l in zip(axes, LANGS):
        bank = torch.load(resolve(f"runs/judges/phonemes_eq3/{l}/s0") / "centroids.pt", map_location="cpu", weights_only=False)
        cls, n = bank["classes"], bank["counts"].tolist()
        order = np.argsort(n)[::-1]
        kinds = [S.fold_class("sil" if cls[i] == "sil" else phone_class(cls[i])) for i in order]
        ax.bar(range(len(order)), [n[i] for i in order], color=[S.CLASS[k] for k in kinds], width=0.72, edgecolor="none")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([cls[i] for i in order], fontsize=9.5, color=S.INK)
        ax.set_xlim(-0.7, len(order) - 0.3)
        from matplotlib.ticker import FuncFormatter, MultipleLocator

        ax.yaxis.set_major_locator(MultipleLocator(5000 if max(n) > 13000 else 4000))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g} mil" if v else "0"))
        ax.set_title(f"{S.LANG_NAME[l]}")
        S.subtitle(ax, f"{len(cls)} clases · {sum(n):,} cortes de entrenamiento".replace(",", " "))
    S.key(fig, [(c, S.CLASS[c]) for c in S.CLASS_ORDER], loc="upper right", bbox_to_anchor=(0.92, 0.995))
    S.save(fig, OUT / "inventario")
    plt.close(fig)


FIGS = {
    "resultado": fig_resultado, "curvas": fig_curvas, "por_palabra": fig_por_palabra,
    "latent_fonemas": fig_latent_fonemas, "latent_palabras": fig_latent_palabras,
    "autoencoder_fonemas": lambda: fig_autoencoder("phonemes"), "autoencoder_palabras": lambda: fig_autoencoder("words"),
    "segmentacion": fig_segmentacion, "recorte": fig_recorte, "alineacion": fig_alineacion,
    "consistencia": fig_consistencia, "inventario": fig_inventario,
}


def main(argv=None):
    global OUT
    import matplotlib

    matplotlib.use("Agg")
    S.apply()
    OUT = records_root() / "figuras"
    names = (argv if argv is not None else sys.argv[1:]) or list(FIGS)
    for n in names:
        print("figura", n, flush=True)
        FIGS[n]()


if __name__ == "__main__":
    main()
