"""Análisis complementario: cómo organizan las redes sus espacios latentes (paper §7.6).

No entra en la medida principal. Pregunta qué estructura tienen los espacios que usan TinyEyes y
TinyReader, por idioma:

1. Espacio del juez de fonemas (centroides de cada fonema, sin ``sil``):
   - RSA: correlación de Spearman entre la distancia en el espacio y la distancia en rasgos
     fonéticos (utils/phon_features.py), con p por permutación de etiquetas;
   - silueta por rasgo (modo, lugar, sonoridad, altura, ...): ¿los fonemas que comparten el rasgo
     quedan juntos? Se compara con la silueta de etiquetas permutadas;
   - PCA 2D, árbol jerárquico (enlace promedio) y vecino más cercano de cada fonema;
   - entre idiomas: Spearman entre las matrices de distancia de los fonemas compartidos.
2. Espacio del juez de palabras (centroides de las 1200 palabras):
   - RSA con la distancia de edición fonémica normalizada (test de Mantel por permutación);
   - vecinos: de los 5 vecinos más cercanos de cada palabra, cuántos comparten el primer fonema, el
     último o el largo, frente a lo esperable al azar;
   - PCA y t-SNE 2D (para la app y la figura).
3. Errores de TinyReader en test (5 semillas): cuando elige otra palabra, cuán lejos está de la
   correcta (distancia de edición, frente a una palabra de test al azar) y, en la lectura, si la
   elegida se parece más a la lectura por regla que la correcta.

Distancia: euclídea. Es la geometría con la que se entrenan TinyEyes y TinyReader (MSE al
centroide) y con la que mide el clasificador lineal del juez. La correlación con la distancia
coseno se informa como sensibilidad.

Salida: experiments/latent/{summary.json,<lang>.json,latent_fonemas.png,latent_palabras.png}.
Uso: .venv/bin/python scripts/analyze_latent.py [--langs es fr en] [--perms 2000]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PHON_JUDGE = "runs/judges/phonemes_eq3/{lang}/s0"
WORD_JUDGE = "runs/judges/words_eq3/{lang}/s{seed}"
from workspace import records_root, resolve, rules_path, runs_root  # noqa: E402

OUT = records_root() / "latent"


# ---------- utilidades ----------
def upper(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices(len(m), 1)]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def euclid(x: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import cdist

    return cdist(x, x)


def cosine_dist(x: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import cdist

    return cdist(x, x, metric="cosine")


def mantel(d_latent: np.ndarray, d_ref: np.ndarray, perms: int, seed: int = 0) -> dict:
    """Spearman entre dos matrices de distancia, con p por permutación de las filas/columnas de d_ref."""
    from scipy.stats import rankdata

    iu = np.triu_indices(len(d_ref), 1)
    ra = rankdata(d_latent[iu])
    ra = (ra - ra.mean()) / ra.std()
    rb_full = np.zeros_like(d_ref, dtype=float)
    rb_full[iu] = rankdata(d_ref[iu])
    rb_full = rb_full + rb_full.T
    def corr(perm):
        rb = rb_full[np.ix_(perm, perm)][iu]
        rb = (rb - rb.mean()) / rb.std()
        return float((ra * rb).mean())
    n = len(d_ref)
    obs = corr(np.arange(n))
    rng = np.random.default_rng(seed)
    null = np.array([corr(rng.permutation(n)) for _ in range(perms)])
    return {"rho": obs, "p": float((1 + (null >= obs).sum()) / (perms + 1)), "null_mean": float(null.mean()),
            "null_95": float(np.quantile(null, 0.95)), "perms": perms}


def edit(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def edit_matrix(seqs) -> np.ndarray:
    n = len(seqs)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = edit(seqs[i], seqs[j]) / max(len(seqs[i]), len(seqs[j]))
    return m


def pca2(x: np.ndarray):
    from sklearn.decomposition import PCA

    p = PCA(n_components=2, random_state=0).fit(x)
    return p.transform(x), [float(v) for v in p.explained_variance_ratio_]


def load_bank(path: str):
    import torch

    return torch.load(resolve(path) / "centroids.pt", map_location="cpu", weights_only=False)


# ---------- 1. fonemas ----------
def phoneme_space(lang: str, perms: int) -> dict:
    from scipy.cluster.hierarchy import linkage
    from sklearn.metrics import silhouette_score

    from utils.phon_features import FEATURES, NA, broad_class, feature_distance, features

    bank = load_bank(PHON_JUDGE.format(lang=lang))
    keep = [i for i, c in enumerate(bank["classes"]) if c != "sil"]
    classes = [bank["classes"][i] for i in keep]
    x = bank["centroids"].float().numpy()[keep]
    d = euclid(x)
    f = np.array([[feature_distance(a, b) for b in classes] for a in classes], dtype=float)
    rsa = mantel(d, f, perms)
    rsa["rho_cosine"] = spearman(upper(cosine_dist(x)), upper(f))
    rng = np.random.default_rng(1)
    sil = {}
    for feat in FEATURES:
        lab = np.array([features(c)[feat] for c in classes])
        sel = lab != NA
        cnt = Counter(lab[sel])
        sel &= np.array([cnt.get(v, 0) >= 2 for v in lab])
        if len(set(lab[sel])) < 2:
            continue
        ds, ls = d[np.ix_(sel, sel)], lab[sel]
        obs = float(silhouette_score(ds, ls, metric="precomputed"))
        null = np.array([silhouette_score(ds, rng.permutation(ls), metric="precomputed") for _ in range(500)])
        sil[feat] = {"silhouette": obs, "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
                     "p": float((1 + (null >= obs).sum()) / 501), "n": int(sel.sum()), "groups": len(set(ls))}
    coords, var = pca2(x)
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    nn = [classes[k] for k in dd.argmin(1)]
    return {
        "classes": classes,
        "features": {c: features(c) for c in classes},
        "broad": [broad_class(c) for c in classes],
        "pca": coords.round(4).tolist(), "pca_variance": var,
        "nearest": nn,
        "nearest_shares_broad_class": float(np.mean([broad_class(a) == broad_class(b) for a, b in zip(classes, nn)])),
        "linkage": linkage(upper(d), method="average").round(5).tolist(),
        "rsa_features": rsa, "silhouette": sil,
        "_x": x,
    }


def cross_language(spaces: dict) -> dict:
    out = {}
    langs = list(spaces)
    for i, a in enumerate(langs):
        for b in langs[i + 1:]:
            shared = [c for c in spaces[a]["classes"] if c in spaces[b]["classes"]]
            ia = [spaces[a]["classes"].index(c) for c in shared]
            ib = [spaces[b]["classes"].index(c) for c in shared]
            da, db = euclid(spaces[a]["_x"][ia]), euclid(spaces[b]["_x"][ib])
            out[f"{a}-{b}"] = {"shared": shared, "n": len(shared), **mantel(da, db, 2000)}
    return out


# ---------- 2. palabras ----------
def vocab(lang: str):
    with (ROOT / "data" / "lexicon" / lang / "vocab.tsv").open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def knn_shares(d: np.ndarray, seqs, k: int = 5) -> dict:
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    nn = np.argsort(dd, 1)[:, :k]
    keys = {"primer_fonema": [s[0] for s in seqs], "ultimo_fonema": [s[-1] for s in seqs],
            "largo": [len(s) for s in seqs]}
    out = {}
    n = len(seqs)
    for name, v in keys.items():
        v = np.array(v, dtype=object)
        obs = float(np.mean([v[i] == v[j] for i in range(n) for j in nn[i]]))
        cnt = Counter(v.tolist())
        chance = float(sum(c * (c - 1) for c in cnt.values()) / (n * (n - 1)))
        out[name] = {"observado": obs, "azar": chance, "razon": obs / chance if chance else None}
    return out


def word_space(lang: str, perms: int) -> dict:
    from sklearn.manifold import TSNE

    from utils.phon_features import broad_class

    bank = load_bank(WORD_JUDGE.format(lang=lang, seed=0))
    rows = {r["word_id"]: r for r in vocab(lang)}
    ids = bank["classes"]
    seqs = [rows[w]["phonemes"].split() for w in ids]
    x = bank["centroids"].float().numpy()
    d = euclid(x)
    e = edit_matrix(seqs)
    rsa = mantel(d, e, perms)
    rsa["rho_cosine"] = spearman(upper(cosine_dist(x)), upper(e))
    robust = {}
    s1 = resolve(WORD_JUDGE.format(lang=lang, seed=1)) / "centroids.pt"
    if s1.exists():
        b1 = load_bank(WORD_JUDGE.format(lang=lang, seed=1))
        x1 = b1["centroids"].float().numpy()[[b1["classes"].index(w) for w in ids]]
        robust = {"rho_judge_seed1": spearman(upper(euclid(x1)), upper(e)),
                  "rho_between_judges": spearman(upper(euclid(x1)), upper(d))}
    coords, var = pca2(x)
    tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(x)
    words = [{"word_id": w, "word": rows[w]["word"], "phonemes": rows[w]["phonemes"], "split": rows[w]["split"],
              "n_phonemes": len(s), "zipf": float(rows[w]["zipf"]), "onset_class": broad_class(s[0]),
              "pca": [round(float(a), 4) for a in coords[i]], "tsne": [round(float(a), 3) for a in tsne[i]]}
             for i, (w, s) in enumerate(zip(ids, seqs))]
    return {"rsa_edit": rsa, **robust, "knn5": knn_shares(d, seqs), "pca_variance": var, "words": words,
            "_seqs": dict(zip(ids, seqs))}


# ---------- 3. errores de TinyReader ----------
def rule_reading(word_row, rules):
    from utils.g2p_align import parse_alignment

    return [p for g, _ in parse_alignment(word_row["alignment"]) for p in rules[g]["phonemes"]]


def reader_errors(lang: str, seqs: dict, dev) -> dict:
    import torch

    from scripts.eval_independent_judge import reader_outputs

    rules = json.loads(rules_path(lang).read_text(encoding="utf8"))["rules"]
    with (ROOT / "data" / "lexicon" / lang / "align.tsv").open(encoding="utf8", newline="") as fh:
        al = {r["word"]: r for r in csv.DictReader(fh, delimiter="\t") if r["alignment"]}
    vrows = {r["word_id"]: r for r in vocab(lang)}
    bank = load_bank(WORD_JUDGE.format(lang=lang, seed=0))
    classes = bank["classes"]
    W, b = bank["classifier_weight"].float().to(dev), bank["classifier_bias"].float().to(dev)
    out = {}
    for cond in ("oraculo", "lectura"):
        pairs = Counter()
        n_series = 0
        for rd in sorted((runs_root() / "reader" / cond / lang).glob("s*")):
            y, lab, cand, _ = reader_outputs(rd, lang, dev)
            cand = cand.to(dev)
            pred = cand[(y @ W[cand].T + b[cand]).argmax(1)].cpu()
            n_series += len(lab)
            for t, p in zip(lab.tolist(), pred.tolist()):
                if t != p:
                    pairs[(classes[t], classes[p])] += 1
        test_ids = [classes[i] for i in cand.tolist()]
        nd = lambda a, b_: edit(seqs[a], seqs[b_]) / max(len(seqs[a]), len(seqs[b_]))
        errs = [(t, p) for (t, p), c in pairs.items() for _ in range(c)]
        rng = np.random.default_rng(0)
        base = [nd(t, test_ids[rng.integers(len(test_ids))]) for t, _ in errs for _ in range(5)]
        base = [v for v in base if v > 0] or [np.nan]
        res = {"series": n_series, "errors": len(errs), "error_rate": len(errs) / n_series,
               "edit_to_target_errors": float(np.mean([nd(t, p) for t, p in errs])) if errs else None,
               "edit_to_target_random_word": float(np.mean(base))}
        if cond == "lectura" and errs:
            rr = {w: rule_reading(al[vrows[w]["word"]], rules) for w in test_ids}
            closer = [edit(seqs[p], rr[t]) < edit(seqs[t], rr[t]) for t, p in errs]
            rnd = []
            for t, _ in errs:
                o = test_ids[rng.integers(len(test_ids))]
                if o != t:
                    rnd.append(edit(seqs[o], rr[t]) < edit(seqs[t], rr[t]))
            res["chosen_closer_to_rule_reading"] = float(np.mean(closer))
            res["random_word_closer_to_rule_reading"] = float(np.mean(rnd))
        res["top_confusions"] = [{"target": vrows[t]["word"], "chosen": vrows[p]["word"], "count": c,
                                  "target_ph": " ".join(seqs[t]), "chosen_ph": " ".join(seqs[p])}
                                 for (t, p), c in pairs.most_common(15)]
        out[cond] = res
    return out


# ---------- figuras ----------
def figures(ph: dict, wd: dict, langs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"es": "Español", "fr": "Francés", "en": "Inglés"}
    order = ["oclusiva", "fricativa", "africada", "nasal", "lateral", "vibrante", "aproximante",
             "vocal alta", "vocal media-alta", "vocal media", "vocal media-baja", "vocal baja", "diptongo"]
    cmap = plt.get_cmap("tab20")
    col = {k: cmap(i) for i, k in enumerate(order)}
    fig, axes = plt.subplots(1, len(langs), figsize=(5.2 * len(langs), 5))
    for ax, lang in zip(np.atleast_1d(axes), langs):
        s = ph[lang]
        xy = np.array(s["pca"])
        for (x, y), c, bcl in zip(xy, s["classes"], s["broad"]):
            ax.scatter(x, y, color=col[bcl], s=60)
            ax.annotate(c, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=10)
        v = s["pca_variance"]
        ax.set_title(f"{names[lang]} · {len(xy)} fonemas")
        ax.set_xlabel(f"CP1 ({v[0]:.0%})"); ax.set_ylabel(f"CP2 ({v[1]:.0%})")
        ax.grid(alpha=0.25)
    handles = [plt.Line2D([], [], marker="o", ls="", color=col[k], label=k) for k in order]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "latent_fonemas.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(langs), figsize=(5.2 * len(langs), 5))
    for ax, lang in zip(np.atleast_1d(axes), langs):
        ws = wd[lang]["words"]
        xy = np.array([w["tsne"] for w in ws])
        ax.scatter(xy[:, 0], xy[:, 1], c=[col[w["onset_class"]] for w in ws], s=7)
        ax.set_title(f"{names[lang]} · 1200 palabras (t-SNE)")
        ax.set_xticks([]); ax.set_yticks([])
    present = {w["onset_class"] for lang in langs for w in wd[lang]["words"]}
    handles = [plt.Line2D([], [], marker="o", ls="", color=col[k], label=k) for k in order if k in present]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9, frameon=False, title="primer fonema")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "latent_palabras.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    ap.add_argument("--perms", type=int, default=2000)
    args = ap.parse_args(argv)

    import torch

    from training.runner import run_provenance

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prov = run_provenance()
    OUT.mkdir(parents=True, exist_ok=True)
    ph, wd, er = {}, {}, {}
    for lang in args.langs:
        ph[lang] = phoneme_space(lang, args.perms)
        print(lang, "fonemas", round(ph[lang]["rsa_features"]["rho"], 3), flush=True)
        wd[lang] = word_space(lang, min(args.perms, 1000))
        print(lang, "palabras", round(wd[lang]["rsa_edit"]["rho"], 3), flush=True)
        er[lang] = reader_errors(lang, wd[lang]["_seqs"], dev)
        print(lang, "errores", {c: round(v["error_rate"], 3) for c, v in er[lang].items()}, flush=True)
    cross = cross_language(ph)
    figures(ph, wd, args.langs)
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    for lang in args.langs:
        (OUT / f"{lang}.json").write_text(json.dumps(
            {"language": lang, "phonemes": strip(ph[lang]), "words": strip(wd[lang]), "reader_errors": er[lang]},
            ensure_ascii=False))
    summary = {
        "what": "Análisis complementario de espacios latentes (scripts/analyze_latent.py)",
        "distance": "euclídea (coseno como sensibilidad)",
        "phonemes": {l: {k: ph[l][k] for k in ("rsa_features", "silhouette", "nearest_shares_broad_class", "pca_variance")}
                     for l in args.langs},
        "phonemes_cross_language": cross,
        "words": {l: {k: v for k, v in strip(wd[l]).items() if k != "words"} for l in args.langs},
        "reader_errors": {l: {c: {k: v for k, v in r.items() if k != "top_confusions"} for c, r in er[l].items()}
                          for l in args.langs},
        "provenance": prov, "finished": datetime.now().isoformat(timespec="seconds"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
