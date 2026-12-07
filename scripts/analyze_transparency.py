"""Comparación entre idiomas (docs/pasos/05_comparacion.md): efecto ortográfico, curvas y análisis por palabra.

Lee experiments/reader/<condición>/<lang>/s<seed>/{test_report.json, history.jsonl} y escribe
experiments/transparency/summary.json y figuras PNG.

1. Exactitud en las 200 palabras de test (judge_acc) por idioma y condición: media y desvío entre
   semillas.
2. Efecto ortográfico por idioma = lectura − oráculo, y su diferencia con el español; IC 95 % por
   bootstrap jerárquico (semillas, y dentro de cada semilla las palabras), 5000 réplicas.
3. Curvas de aprendizaje (val judge_acc por época) y épocas hasta un criterio relativo a la
   asíntota del oráculo del mismo idioma (90 % de su máximo en val), censuradas en la última época.
4. Por palabra (exploratorio): acierto medio entre semillas frente a la distancia de reparación,
   por idioma; regresión logística (efectos fijos, IRLS) acierto ~ distancia + n_letras + idioma.
5. Modelo mixto (§6.4 del paper; statsmodels): cada serie de prueba (palabra × semilla × serie)
   es un acierto o un error;
   acierto ~ idioma × condición + n_letras + distancia + acierto del juez en la palabra
             + (1 | semilla) + (1 | palabra), palabra anidada en idioma,
   con condición ∈ {oráculo, lectura}. BinomialBayesMixedGLM (Bayes variacional) y, como
   chequeo, un GLM binomial con errores robustos por palabra.

Uso: .venv/bin/python scripts/analyze_transparency.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LANGS = ("es", "fr", "en")
CONDS = ("oraculo", "regla", "lectura", "lectura_azar", "oraculo_azar", "contexto", "regla_ctx")
B = 5000


def load(cond, lang):
    runs = []
    for d in sorted((ROOT / "experiments" / "reader" / cond / lang).glob("s*")):
        rep = json.loads((d / "test_report.json").read_text())
        hist = [json.loads(l) for l in (d / "history.jsonl").read_text().splitlines() if l.strip()]
        runs.append({"seed": rep["seed"], "rep": rep, "hist": hist})
    return runs


def metric(rep):
    return rep["test"].get("judge_acc", rep["test"]["nearest_acc"])


def word_matrix(runs, key):
    """(semillas × palabras) de acierto por palabra; las palabras en el orden del primer informe."""
    ids = [w["word_id"] for w in runs[0]["rep"]["test"]["per_word"]]
    m = np.array([[{w["word_id"]: w[key] for w in r["rep"]["test"]["per_word"]}[i] for i in ids] for r in runs])
    return m, ids


def hboot(a, b, rng, B=B):
    """IC del promedio de a − b con bootstrap jerárquico: semillas con reposición y, dentro de cada
    una, palabras con reposición (a y b son semillas × palabras, emparejadas por palabra)."""
    S, W = a.shape
    out = np.empty(B)
    for k in range(B):
        si = rng.integers(S, size=S)
        wi = rng.integers(W, size=(S, W))
        out[k] = np.mean([a[s, wi[j]].mean() - b[s, wi[j]].mean() for j, s in enumerate(si)])
    return out


def logistic(X, y, iters=50):
    """Regresión logística por IRLS; devuelve coeficientes y errores estándar."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        Wd = p * (1 - p) + 1e-9
        H = X.T @ (X * Wd[:, None])
        beta_new = beta + np.linalg.solve(H, X.T @ (y - p))
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    p = 1 / (1 + np.exp(-X @ beta))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    return beta, np.sqrt(np.diag(cov))


def mixed_model(data) -> dict:
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    judge_acc = {l: {w: v["accuracy"] for w, v in json.loads(
        (ROOT / "experiments" / "judges" / "words_eq3" / l / "s0" / "test_report.json").read_text())["per_class"].items()}
        for l in LANGS}
    rows = []
    for cond in ("oraculo", "lectura"):
        for l in LANGS:
            for r in data[cond][l]:
                draws = int(r["rep"].get("eval_draws", 1))
                for w in r["rep"]["test"]["per_word"]:
                    k = int(round(w["judge_acc"] * draws))
                    for d in range(draws):
                        rows.append({"y": int(d < k), "lang": l, "cond": cond, "seed": f"{l}{r['seed']}",
                                     "word": f"{l}:{w['word_id']}", "n_letters": w["n_letters"],
                                     "distance": w["repair_distance"], "judge_word": judge_acc[l].get(w["word_id"], np.nan),
                                     "w": 1.0 / draws})
    df = pd.DataFrame(rows)
    df["lang"] = pd.Categorical(df["lang"], LANGS)
    df["cond"] = pd.Categorical(df["cond"], ["oraculo", "lectura"])
    for c in ("n_letters", "distance", "judge_word"):
        df[c + "_z"] = (df[c] - df[c].mean()) / df[c].std()
    formula = "y ~ C(lang) * C(cond) + n_letters_z + distance_z + judge_word_z"
    vb = BinomialBayesMixedGLM.from_formula(formula, {"seed": "0 + C(seed)", "word": "0 + C(word)"}, df).fit_vb()
    fe = {n: {"mean": float(m), "sd": float(s)} for n, m, s in zip(vb.model.exog_names, vb.fe_mean, vb.fe_sd)}
    vc = {n: float(np.exp(m)) for n, m in zip(vb.model.vcp_names, vb.vcp_mean)}
    glm = smf.glm(formula, df, family=sm.families.Binomial(), freq_weights=df["w"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["word"])[0]})
    keys = [k for k in glm.params.index if ":" in k or k in ("C(cond)[T.lectura]", "distance_z", "n_letters_z", "judge_word_z")]
    return {"formula": formula + " + (1|semilla) + (1|palabra)", "n_obs": int(len(df)), "n_words": int(df["word"].nunique()),
            "covariables_estandarizadas": True,
            "bayes_vb": {"fixed": fe, "random_sd": vc},
            "glm_cluster_palabra": {k: {"coef": float(glm.params[k]), "se": float(glm.bse[k]),
                                        "ci95": [float(x) for x in glm.conf_int().loc[k]]} for k in keys},
            "nota": "Interacciones C(lang)[T.fr/en]:C(cond)[T.lectura] = efecto ortográfico en escala logit, respecto del español."}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils.provenance import git_info

    rng = np.random.default_rng(0)
    data = {c: {l: load(c, l) for l in LANGS} for c in CONDS}
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "scripts/analyze_transparency.py",
           "commit": git_info(ROOT)["commit"], "bootstrap_B": B, "accuracy": {}, "effect": {}, "epochs_to_criterion": {}}
    for c in CONDS:
        out["accuracy"][c] = {}
        for l in LANGS:
            v = [metric(r["rep"]) for r in data[c][l]]
            out["accuracy"][c][l] = {"n_seeds": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                                     "values": v, "metric": "judge_acc" if "judge_acc" in data[c][l][0]["rep"]["test"] else "nearest_acc"}
    # efecto ortográfico: lectura − oráculo (emparejado por semilla y palabra)
    eff = {}
    for l in LANGS:
        a, ids = word_matrix(data["lectura"][l], "judge_acc")
        b, ids2 = word_matrix(data["oraculo"][l], "judge_acc")
        assert ids == ids2
        eff[l] = (a, b)
        bs = hboot(a, b, rng)
        out["effect"][l] = {"lectura_menos_oraculo": float((a - b).mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    for l in ("fr", "en"):
        a_l, b_l = eff[l]
        a_e, b_e = eff["es"]
        bs_l, bs_e = hboot(a_l, b_l, rng, 2000), hboot(a_e, b_e, rng, 2000)
        d = bs_l - bs_e
        out["effect"][f"{l}_menos_es"] = {"value": float((a_l - b_l).mean() - (a_e - b_e).mean()),
                                          "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    a_f, b_f = eff["fr"]
    a_n, b_n = eff["en"]
    d = hboot(a_n, b_n, rng, 2000) - hboot(a_f, b_f, rng, 2000)
    out["effect"]["en_menos_fr"] = {"value": float((a_n - b_n).mean() - (a_f - b_f).mean()),
                                    "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    # tamaño de grano: ganancia de la condición contexto sobre la lectura letra por letra
    out["grain_size"] = {}
    for l in LANGS:
        a, ids = word_matrix(data["contexto"][l], "judge_acc")
        b, ids2 = word_matrix(data["lectura"][l], "judge_acc")
        assert ids == ids2
        bs = hboot(a, b, rng, 2000)
        out["grain_size"][l] = {"contexto_menos_lectura": float((a - b).mean()),
                                "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    # curvas y épocas hasta criterio
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    colors = {"oraculo": "#1f8a70", "regla": "#c98a12", "lectura": "#534AB7"}
    for ax, l in zip(axes, LANGS):
        crit = 0.9 * max(max(h["val_judge_acc"] for h in r["hist"]) for r in data["oraculo"][l])
        out["epochs_to_criterion"][l] = {"criterion_val_judge_acc": crit}
        for c in ("oraculo", "regla", "lectura"):
            curves = [np.array([h["val_judge_acc"] for h in r["hist"]]) for r in data[c][l]]
            n = min(map(len, curves))
            M = np.stack([x[:n] for x in curves])
            ax.plot(M.mean(0), color=colors[c], label=c)
            ax.fill_between(range(n), M.mean(0) - M.std(0), M.mean(0) + M.std(0), color=colors[c], alpha=0.2)
            ep = [int(np.argmax(x >= crit)) if (x >= crit).any() else None for x in curves]
            out["epochs_to_criterion"][l][c] = {"epochs": ep, "censored": sum(e is None for e in ep),
                                                "median": float(np.median([e if e is not None else n for e in ep])),
                                                "auc": float(np.mean([x[:n].mean() for x in curves]))}
        ax.set_title({"es": "Español", "fr": "Francés", "en": "Inglés"}[l])
        ax.set_xlabel("época")
        ax.axhline(crit, color="#888", lw=0.8, ls="--")
    axes[0].set_ylabel("exactitud en val (200 palabras)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    od = ROOT / "experiments" / "transparency"
    od.mkdir(parents=True, exist_ok=True)
    fig.savefig(od / "curvas.png", dpi=150)
    # por palabra
    rows = []
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for li, l in enumerate(LANGS):
        a, ids = word_matrix(data["lectura"][l], "judge_acc")
        info = {w["word_id"]: w for w in data["lectura"][l][0]["rep"]["test"]["per_word"]}
        acc = a.mean(0)
        dist = np.array([info[i]["repair_distance"] for i in ids])
        for i, wid in enumerate(ids):
            rows.append((li, dist[i], info[wid]["n_letters"], a[:, i]))
        ds = sorted(set(dist))
        means = [acc[dist == d].mean() for d in ds]
        ns = [int((dist == d).sum()) for d in ds]
        ax.plot(ds, means, "o-", label=l)
        out.setdefault("per_word", {})[l] = {"distance": [int(d) for d in ds], "accuracy": [float(m) for m in means], "n_words": ns,
                                              "spearman_r": float(__import__("scipy.stats").stats.spearmanr(dist, acc).statistic)}
    ax.set_xlabel("distancia de reparación (lectura por regla vs. real)")
    ax.set_ylabel("acierto en test (lectura)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(od / "por_palabra.png", dpi=150)
    X, y = [], []
    for li, dist, nl, hits in rows:
        for h in hits:
            X.append([1.0, dist, nl, li == 1, li == 2])
            y.append(h)
    X, y = np.array(X, float), np.array(y, float)
    beta, se = logistic(X, y)
    names = ["intercepto", "distancia_reparacion", "n_letras", "idioma_fr", "idioma_en"]
    out["logistic_exploratorio"] = {"formula": "acierto ~ distancia + n_letras + idioma (efectos fijos; semillas como observaciones)",
                                    "coef": dict(zip(names, map(float, beta))), "se": dict(zip(names, map(float, se)))}
    out["mixed_model"] = mixed_model(data)
    (od / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"accuracy": {c: {l: round(v["mean"], 4) for l, v in d.items()} for c, d in out["accuracy"].items()},
                      "effect": out["effect"], "grain_size": out["grain_size"], "epochs": {l: {c: v[c]["median"] for c in ("oraculo", "regla", "lectura")}
                                                          for l, v in out["epochs_to_criterion"].items()},
                      "per_word": {l: v["spearman_r"] for l, v in out["per_word"].items()},
                      "logistic": out["logistic_exploratorio"]["coef"],
                      "mixed_fixed": {k: v for k, v in out["mixed_model"]["bayes_vb"]["fixed"].items()},
                      "mixed_random_sd": out["mixed_model"]["bayes_vb"]["random_sd"],
                      "glm_cluster": out["mixed_model"]["glm_cluster_palabra"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
