"""Las figuras del paper, dibujadas al tamaño en que se imprimen y con el estilo de la app
(utils/figstyle.py).

No calcula ninguna cifra nueva: dibuja lo que ya dejaron la corrida y los análisis posteriores
(transparency/, estadistica/, latent/, autoencoder/), la opacidad prerregistrada
(experiments/opacity/opacity.json), los datos de data/ y los centroides de los jueces. La única
excepción es la proyección de 2 dimensiones del autoencoder, que no se guardó: se vuelve a entrenar
con la misma receta y semilla sobre las imágenes auditivas en caché y se guarda en
runs/autoencoder/codigo2d_*.npz (es una ilustración; las medidas de §7.8 son las del código de 8 d).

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
    return f"{v:.{nd}f}".replace(".", ",").replace("-", "−")


def pct_axis(ax, axis="y", nd=0):
    from matplotlib.ticker import FuncFormatter

    f = FuncFormatter(lambda v, _: f"{v * 100:.{nd}f}".replace(".", ",") + " %")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def halo(t, w=2.2):
    import matplotlib.patheffects as pe

    t.set_path_effects([pe.withStroke(linewidth=w, foreground=S.SURFACE)])
    return t


def chip(ax, x, y, text, fc=S.SURFACE, ec="none", color=S.INK, size=7, **kw):
    return ax.text(x, y, text, fontsize=size, color=color, ha="center", va="center", zorder=7,
                   bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.45", fc=fc, ec=ec, lw=0.5), **kw)


# ---------------------------------------------------------------- opacidad (§4.2)
def fig_opacidad():
    O = json.loads((ROOT / "experiments" / "opacity" / "opacity.json").read_text())["langs"]
    f, ax = S.fig(1.45)
    for k, l in enumerate(LANGS):
        h = O[l]["scopes"]["vocab"]["H_PG"]["type"]
        v = h["value"]
        lo, hi = h["ci"]
        y = 2 - k
        ax.barh(y, v, height=0.52, color=S.LANG[l])
        ax.plot([lo, hi], [y, y], color=S.INK, lw=1.0)
        # tres decimales, como PREREGISTRO.md
        S.label(ax, hi + 0.03, y, f"{comma(v, 3)} bits  [{comma(lo, 3)}; {comma(hi, 3)}]", color=S.INK2, size=7)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([S.LANG_NAME[l] for l in LANGS], fontsize=7.8, color=S.INK)
    ax.set_xlim(0, 1.95)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("H(fonema | letra), bits por tipo")
    S.comma_axis(ax, "x", 2)
    S.title(ax, "Opacidad del vocabulario del experimento", "1200 palabras por idioma; IC 95 % por bootstrap sobre palabras; prerregistrada")
    S.save(f, OUT / "opacidad")


# ---------------------------------------------------------------- resultado principal (§7.3)
def fig_resultado():
    from matplotlib.ticker import MultipleLocator

    T = rec("transparency", "summary.json")
    E = rec("estadistica", "summary.json")["efecto_ortografico_pruebas"]["contrastes"]
    f, (a1, a2) = S.fig(2.75, ncols=2, gridspec_kw={"width_ratios": [1.3, 1]})
    offs = {"oraculo": -0.25, "regla": 0.0, "lectura": 0.25}
    rng = np.random.default_rng(0)
    for i, l in enumerate(LANGS):
        for c, dx in offs.items():
            v = np.array(T["accuracy"][c][l]["values"])
            x = i + dx
            a1.scatter(x + rng.uniform(-0.04, 0.04, len(v)), v, s=7, color=S.COND[c], alpha=0.5, lw=0, zorder=2)
            a1.plot([x - 0.085, x + 0.085], [v.mean()] * 2, color=S.COND[c], lw=2.4, zorder=3)
    for c in offs:
        v = np.mean(T["accuracy"][c]["en"]["values"])
        S.label(a1, 2 + offs[c] + 0.12, v, f"{comma(v * 100)} %", color=S.INK2, size=6.6)
    a1.set_xticks(range(3))
    a1.set_xticklabels([S.LANG_NAME[l] for l in LANGS], fontsize=7.8, color=S.INK)
    a1.set_xlim(-0.5, 2.75)
    a1.set_ylim(0.765, 0.99)
    a1.yaxis.set_major_locator(MultipleLocator(0.05))
    pct_axis(a1)
    a1.spines["left"].set_visible(False)
    S.title(a1, "Exactitud en 200 palabras nunca leídas", "cada punto, una semilla; la raya, la media de 5")
    S.key(a1, [(S.COND_NAME[c], S.COND[c]) for c in offs], loc="lower left", ncol=3)

    for k, l in enumerate(LANGS):
        e = T["effect"][l]
        v, lo, hi = e["lectura_menos_oraculo"] * 100, e["ci95"][0] * 100, e["ci95"][1] * 100
        y = 2 - k
        a2.plot([lo, hi], [y, y], color=S.COND["lectura"], lw=4.5, alpha=0.3, solid_capstyle="round")
        S.dot(a2, v, y, S.COND["lectura"], s=30, z=4)
        p = E[l]["p_holm"]
        ptxt = "p_Holm < 0,001" if p < 0.001 else f"p_Holm = {comma(p, 2)}"
        S.label(a2, -18.6, y + 0.3, S.LANG_NAME[l], color=S.INK, size=7.6, weight="bold", ha="left")
        S.label(a2, -18.6, y - 0.3, f"{comma(v)} pts  [{comma(lo)}; {comma(hi)}]  ·  {ptxt}", color=S.INK2, size=6.6, ha="left")
    a2.axvline(0, color=S.INK2, lw=0.7)
    a2.set_xlim(-18.8, 2.5)
    a2.set_ylim(-0.7, 2.75)
    a2.set_yticks([])
    a2.grid(axis="y", visible=False)
    a2.spines["left"].set_visible(False)
    a2.set_xlabel("lectura − oráculo (puntos)")
    a2.set_xticks([-15, -10, -5, 0])
    S.comma_axis(a2, "x")
    S.title(a2, "Efecto ortográfico", "IC 95 %: bootstrap jerárquico; p corregido (§7.7)")
    S.save(f, OUT / "resultado")


# ---------------------------------------------------------------- curvas (§7.3)
def fig_curvas():
    T = rec("transparency", "summary.json")
    f, axes = S.fig(2.35, ncols=3, sharey=True)
    for ax, l in zip(axes, LANGS):
        crit = T["epochs_to_criterion"][l]["criterion_val_judge_acc"]
        for c in ("oraculo", "regla", "lectura"):
            curves = [[json.loads(x)["val_judge_acc"] for x in (d / "history.jsonl").read_text().splitlines() if x.strip()]
                      for d in sorted((records_root() / "reader" / c / l).glob("s*"))]
            n = min(map(len, curves))
            M = np.array([x[:n] for x in curves])
            ep = np.arange(1, n + 1)
            ax.fill_between(ep, M.mean(0) - M.std(0), M.mean(0) + M.std(0), color=S.COND[c], alpha=0.14, lw=0)
            ax.plot(ep, M.mean(0), color=S.COND[c], lw=1.3)
        ax.axhline(crit, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
        ax.text(1.12, crit + 0.015, "criterio", fontsize=6.3, color=S.INK2)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.minorticks_off()
        ax.set_xlim(1, 150)
        ax.set_ylim(0.3, 1.0)
        ax.set_xlabel("época (escala log.)")
        ax.spines["left"].set_visible(False)
        S.title(ax, S.LANG_NAME[l])
    pct_axis(axes[0])
    axes[0].set_ylabel("exactitud en validación")
    S.key(f, [(S.COND_NAME[c], S.COND[c]) for c in ("oraculo", "regla", "lectura")], loc="outside lower center")
    S.save(f, OUT / "curvas")


# ---------------------------------------------------------------- por palabra (§7.4)
def fig_por_palabra():
    T = rec("transparency", "summary.json")["per_word"]
    f, ax = S.fig(2.4)
    for l in LANGS:
        d, a, n = np.array(T[l]["distance"]), np.array(T[l]["accuracy"]), np.array(T[l]["n_words"])
        keep = n >= 3
        ax.plot(d[keep], a[keep], color=S.LANG[l], lw=1.2)
        ax.scatter(d[keep], a[keep], s=6 + 2.2 * n[keep] ** 0.8, color=S.LANG[l], edgecolor=S.SURFACE, lw=0.7, zorder=3)
        S.label(ax, d[keep][-1] + 0.18, a[keep][-1], S.LANG_NAME[l], color=S.INK2, size=7)
    ax.set_xlabel("distancia de reparación (ediciones entre la lectura por regla y la palabra real)")
    pct_axis(ax)
    ax.set_ylim(0.68, 1.02)
    ax.set_xlim(-0.3, 7.9)
    ax.spines["left"].set_visible(False)
    S.title(ax, "Acierto por palabra según cuánto hay que reparar",
            "lectura, promedio de 5 semillas; el tamaño del punto es la cantidad de palabras (≥ 3)")
    S.save(f, OUT / "por_palabra")


# ---------------------------------------------------------------- espacios de los jueces (§7.6)
def fig_latent_fonemas():
    f, axes = S.fig(2.55, ncols=3)
    for ax, l in zip(axes, LANGS):
        P = rec("latent", f"{l}.json")["phonemes"]
        xy = np.array(P["pca"])
        cl = [S.fold_class(b) for b in P["broad"]]
        for (x, y), c, ph in zip(xy, cl, P["classes"]):
            S.dot(ax, x, y, S.CLASS[c], s=20)
            halo(ax.text(x, y, " " + ph, fontsize=7, color=S.INK, va="center", ha="left", zorder=5))
        v = P["pca_variance"]
        S.frame(ax, f"CP1 ({comma(v[0] * 100, 0)} % de la varianza)", f"CP2 ({comma(v[1] * 100, 0)} %)")
        ax.margins(0.12)
        S.title(ax, S.LANG_NAME[l], f"{len(xy)} fonemas")
    S.key(f, [(c, S.CLASS[c]) for c in S.CLASS_ORDER[:5]], loc="outside lower center")
    S.save(f, OUT / "latent_fonemas")


def fig_latent_palabras():
    f, axes = S.fig(2.5, ncols=3)
    for ax, l in zip(axes, LANGS):
        W = rec("latent", f"{l}.json")["words"]["words"]
        xy = np.array([w["tsne"] for w in W])
        cl = [S.fold_class(w["onset_class"]) for w in W]
        ax.scatter(xy[:, 0], xy[:, 1], s=2.5, c=[S.CLASS[c] for c in cl], lw=0, alpha=0.9, rasterized=True)
        S.frame(ax, "t-SNE 1", "t-SNE 2")
        S.title(ax, S.LANG_NAME[l], "1200 palabras · color: su primer fonema")
    S.key(f, [(c, S.CLASS[c]) for c in S.CLASS_ORDER[:5]], loc="outside lower center")
    S.save(f, OUT / "latent_palabras")


# ---------------------------------------------------------------- autoencoder (§7.8)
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

    from utils.phon_features import broad_class

    import matplotlib.pyplot as plt

    f = plt.figure(figsize=(S.WIDTH, 4.8))
    rows = f.subfigures(2, 1, hspace=0.02)
    axes = np.array([rows[0].subplots(1, 3), rows[1].subplots(1, 3)])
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
        idx = rng.permutation(len(z))[:8000]
        zz, cc, ss = z[idx], np.array(cl)[idx], src[idx]
        for i, (lab, colors) in enumerate([(cc, S.CLASS), (ss, S.SOURCE)]):
            ax = axes[i, j]
            ax.scatter(zz[:, 0], zz[:, 1], s=0.9, c=[colors[v] for v in lab], lw=0, alpha=0.5, rasterized=True)
            S.frame(ax, "código 1" if i == 1 else None, "código 2" if j == 0 else None)
            if i == 0:
                S.title(ax, S.LANG_NAME[l], "color: clase del fonema" if judge == "phonemes" else "color: clase del primer fonema")
            else:
                S.title(ax, "", "color: fuente del audio")
    S.key(rows[0], [(c, S.CLASS[c]) for c in S.CLASS_ORDER], loc="outside lower center", ncol=6)
    S.key(rows[1], [(S.SOURCE_NAME[s], S.SOURCE[s]) for s in ("Piper", "MSWC")], loc="outside lower center")
    S.save(f, OUT / f"autoencoder_{'fonemas' if judge == 'phonemes' else 'palabras'}")


# ---------------------------------------------------------------- datos (§4)
def fig_segmentacion():
    import matplotlib.pyplot as plt

    import figures_data as F

    f = plt.figure(figsize=(S.WIDTH, 6.6))
    sub = f.subfigures(3, 1, hspace=0.03)
    cmap = S.spectro_cmap()
    for i, l in enumerate(LANGS):
        w = F.SEG_WORDS[l]
        exs = [(F.piper_example(l, w), "Piper", "límites de la síntesis"), (F.mswc_example(l, w), "MSWC", "alineación forzada")]
        axes = sub[i].subplots(2, 2, height_ratios=[0.32, 1], sharex="col")
        for j, (ex, src, how) in enumerate(exs):
            aw, asx = axes[0, j], axes[1, j]
            a = ex["audio"]
            t = np.arange(len(a)) / F.SR * 1000
            k = max(1, len(a) // 700)
            e = np.abs(a)[: len(a) // k * k].reshape(-1, k).max(1)
            te = t[: len(a) // k * k].reshape(-1, k).mean(1)
            aw.fill_between(te, -e, e, color=S.MUTED, lw=0)
            aw.set_axis_off()
            asx.imshow(F.log_mel(a), origin="lower", aspect="auto", cmap=cmap, extent=[0, t[-1], 0, 80], rasterized=True)
            asx.grid(False)
            for sp in asx.spines.values():
                sp.set_visible(False)
            asx.set_yticks([0, 40, 80] if j == 0 else [])
            for seg in ex["segments"]:
                lab, s0, s1 = seg[0], seg[1], seg[2]
                for ax, c in ((asx, "white"), (aw, S.INK2)):
                    ax.axvline(s0, color=c, lw=0.6, alpha=0.9)
                    ax.axvline(s1, color=c, lw=0.6, alpha=0.9)
                chip(asx, (s0 + s1) / 2, 71, f"/{lab}/", size=6.6)
            extra = (f"{ex['voice']} · {how}" if src == "Piper" else f"un hablante real · {how} · PER {comma(ex['per'], 2)}")
            S.title(aw, f"{S.LANG_NAME[l]} «{w}» · {src}", extra)
            asx.set_xlabel("ms", labelpad=1)
            if j == 0:
                asx.set_ylabel("banda de mel")
    S.save(f, OUT / "segmentacion")


def fig_recorte():
    from matplotlib.patches import FancyBboxPatch

    import figures_data as F

    ex = F.piper_example("es", "chico")
    a = ex["audio"]
    t = np.arange(len(a)) / F.SR * 1000
    f, ax = S.fig(2.25)
    k = max(1, len(a) // 900)
    e = np.abs(a)[: len(a) // k * k].reshape(-1, k).max(1)
    te = t[: len(a) // k * k].reshape(-1, k).mean(1)
    e = 0.85 * e / e.max()
    ax.fill_between(te, 1 - e, 1 + e, color=S.MUTED, lw=0)
    segs = ex["segments"]
    for kk, (lab, cs, ce, ws, we, pos) in enumerate(segs):
        y = -0.15 - kk * 0.42
        ax.add_patch(FancyBboxPatch((ws, y - 0.13), we - ws, 0.26, boxstyle="round,pad=0,rounding_size=5", fc="#dfe3f7", ec="none", mutation_aspect=0.03))
        ax.add_patch(FancyBboxPatch((cs, y - 0.13), ce - cs, 0.26, boxstyle="round,pad=0,rounding_size=5", fc=S.SOURCE["Piper"], ec="none", mutation_aspect=0.03))
        ax.text(ws - 7, y, f"/{lab}/", ha="right", va="center", fontsize=7.6, color=S.INK, fontweight="bold")
        ax.text(we + 7, y, f"núcleo {ce - cs:.0f} ms · corte {we - ws:.0f} ms", ha="left", va="center", fontsize=6.6, color=S.INK2)
        ax.plot([cs, cs], [y + 0.13, 1 - 0.9], color=S.SOURCE["Piper"], lw=0.5, alpha=0.35)
    y = -0.15 - len(segs) * 0.42
    for lab, cs, ce, ws, we, pos in ex["silences"]:
        ax.add_patch(FancyBboxPatch((ws, y - 0.13), we - ws, 0.26, boxstyle="round,pad=0,rounding_size=5", fc="#eceae4", ec="none", mutation_aspect=0.03))
        ax.text((ws + we) / 2, y, "silencio", ha="center", va="center", fontsize=6.6, color=S.INK2)
    ax.set_xlim(-55, t[-1] + 190)
    ax.set_ylim(y - 0.3, 1.9)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("ms")
    S.title(ax, f"Cómo se arma cada corte: «chico», {ex['voice']}",
            "azul: el segmento que da la síntesis · celeste: el corte, con 20 ms de margen a cada lado")
    S.save(f, OUT / "recorte")


def fig_alineacion():
    from matplotlib.patches import FancyBboxPatch, PathPatch
    from matplotlib.path import Path as MPath

    import figures_data as F

    rules = {l: json.loads(rules_path(l).read_text(encoding="utf8"))["rules"] for l in LANGS}
    f, axes = S.fig(3.9, ncols=3, nrows=3)
    for i, l in enumerate(LANGS):
        va = F.vocab_align(l)
        for j, w in enumerate(F.ALIGN_WORDS[l]):
            ax = axes[i, j]
            ax.set_axis_off()
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ali = F.parse_alignment(va[w]["alignment"])
            n = len(ali)
            xs = np.linspace(0.26, 0.95, n)
            step = (0.95 - 0.26) / max(1, n - 1)
            wbox = min(0.095, step * 0.82)
            for k, (g, ps) in enumerate(ali):
                x = xs[k]
                ax.add_patch(FancyBboxPatch((x - wbox / 2, 0.72), wbox, 0.18, boxstyle="round,pad=0,rounding_size=0.02",
                                            fc="#f1efe9", ec="none"))
                ax.text(x, 0.81, g, ha="center", va="center", fontsize=10, fontweight="bold", color=S.INK)
                rule = rules[l].get(g, {}).get("phonemes") or []
                ok = list(ps) == list(rule)
                if ps:
                    for q, p in enumerate(ps):
                        px = x + (q - (len(ps) - 1) / 2) * min(0.06, step * 0.5)
                        ax.add_patch(PathPatch(MPath([(x, 0.71), (x, 0.6), (px, 0.57), (px, 0.49)], [1, 4, 4, 4]),
                                               fc="none", ec=S.COND["lectura"], lw=1.0))
                        ax.text(px, 0.41, p, ha="center", va="center", fontsize=9, color=S.COND["lectura"])
                else:
                    ax.text(x, 0.47, "∅", ha="center", va="center", fontsize=8, color=S.MUTED)
                chip(ax, x, 0.12, "+".join(rule) if rule else "∅", fc=S.OK_BG if ok else S.BAD_BG, size=6.8)
            ax.text(0.0, 0.81, "letras", ha="left", va="center", fontsize=6.3, color=S.INK2)
            ax.text(0.0, 0.41, "fonemas", ha="left", va="center", fontsize=6.3, color=S.INK2)
            ax.text(0.0, 0.12, "regla", ha="left", va="center", fontsize=6.3, color=S.INK2)
            ax.set_title(f"{S.LANG_NAME[l]} «{w}»  /{va[w]['phonemes']}/", fontsize=7.6, loc="left", pad=1)
    f.text(0.5, 0.0, "regla en verde: coincide con lo que la letra hace en esa palabra · en rojo: no coincide · ∅: letra muda",
           ha="center", va="bottom", fontsize=6.6, color=S.INK2)
    S.save(f, OUT / "alineacion")


def fig_consistencia():
    from collections import Counter, defaultdict

    import figures_data as F

    rules = {l: json.loads(rules_path(l).read_text(encoding="utf8"))["rules"] for l in LANGS}
    f, axes = S.fig(2.65, ncols=3, sharey=True)
    cols = [S.COND["lectura"], "#9bd3c2", "#d4e9e2", "#eceae4"]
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
            parts.append(("", tot - sum(n for _, n in parts)))
            x = 0
            for (lab, n), col in zip(parts, cols):
                w = n / tot
                if w <= 0:
                    continue
                ax.barh(yi, w, left=x, color=col, height=0.66, edgecolor=S.SURFACE, linewidth=1.2)
                if w > 0.09 and lab:
                    ax.text(x + w / 2, yi, lab, ha="center", va="center", fontsize=6.6, color="white" if col == cols[0] else S.INK)
                x += w
        ax.set_yticks(range(len(F.COMMON_LETTERS)))
        ax.set_yticklabels([f"«{g}»" for g in F.COMMON_LETTERS], fontsize=7.4, color=S.INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        pct_axis(ax, "x")
        S.title(ax, S.LANG_NAME[l])
    S.key(f, [("la regla de la letra", cols[0]), ("2.º sonido", cols[1]), ("3.º", cols[2]), ("otros", cols[3])], loc="outside lower center")
    S.save(f, OUT / "consistencia")


def fig_inventario():
    import torch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    from utils.piper_synth import phone_class

    f, axes = S.fig(4.3, nrows=3)
    for ax, l in zip(axes, LANGS):
        bank = torch.load(resolve(f"runs/judges/phonemes_eq3/{l}/s0") / "centroids.pt", map_location="cpu", weights_only=False)
        cls, n = bank["classes"], bank["counts"].tolist()
        order = np.argsort(n)[::-1]
        kinds = [S.fold_class("sil" if cls[i] == "sil" else phone_class(cls[i])) for i in order]
        ax.bar(range(len(order)), [n[i] for i in order], color=[S.CLASS[k] for k in kinds], width=0.7)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([cls[i] for i in order], fontsize=7.4, color=S.INK)
        ax.set_xlim(-0.7, 41.5)
        ax.yaxis.set_major_locator(MultipleLocator(5000))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g} mil" if v else "0"))
        ax.grid(axis="x", visible=False)
        ax.spines["left"].set_visible(False)
        S.title(ax, S.LANG_NAME[l], f"{len(cls)} clases · {sum(n):,} cortes de entrenamiento".replace(",", " "))
    S.key(f, [(c, S.CLASS[c]) for c in S.CLASS_ORDER], loc="outside lower center")
    S.save(f, OUT / "inventario")


FIGS = {
    "opacidad": fig_opacidad, "resultado": fig_resultado, "curvas": fig_curvas, "por_palabra": fig_por_palabra,
    "latent_fonemas": fig_latent_fonemas, "latent_palabras": fig_latent_palabras,
    "autoencoder_fonemas": lambda: fig_autoencoder("phonemes"), "autoencoder_palabras": lambda: fig_autoencoder("words"),
    "segmentacion": fig_segmentacion, "recorte": fig_recorte, "alineacion": fig_alineacion,
    "consistencia": fig_consistencia, "inventario": fig_inventario,
}


def main(argv=None):
    global OUT
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S.apply()
    OUT = records_root() / "figuras"
    names = (argv if argv is not None else sys.argv[1:]) or list(FIGS)
    for n in names:
        print("figura", n, flush=True)
        FIGS[n]()
        plt.close("all")


if __name__ == "__main__":
    main()
