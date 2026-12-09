"""Análisis estadístico de la corrida citable, posterior a ella (§6.4 y §7.7 del paper).

No entrena nada ni cambia ninguna cifra de la corrida: lee sus informes y escribe
<corrida>/experiments/estadistica/summary.json. Completa lo que analyze_transparency.py dejó
pendiente:

1. Modelo mixto por palabra (el de §6.4), por máxima verosimilitud con aproximación de Laplace
   (utils/glmm.py; antes, con Bayes variacional, no convergía):
     acierto ~ idioma × condición + n_letras + distancia + acierto del juez en la palabra
               + (1 | palabra) + (1 | corrida de TinyReader)
   condición ∈ {oráculo, lectura}; cada corrida es un idioma × condición × semilla. Razones de odds
   con IC 95 % de Wald, y prueba de razón de verosimilitudes de la interacción idioma × condición
   (el efecto ortográfico, 2 gl). Sensibilidad: el mismo modelo sin covariables por palabra.
2. Pruebas del efecto ortográfico (los seis contrastes de la tabla 7). La unidad es la palabra
   (promedio entre semillas): dentro de un idioma, permutación con cambio de signo de la diferencia
   lectura − oráculo de cada palabra; entre idiomas, permutación de la etiqueta de idioma. 20 000
   permutaciones, p a dos colas y corrección de Holm sobre los seis contrastes. Tamaño del efecto:
   h de Cohen entre las exactitudes.
3. Juez independiente: lectura − oráculo con el juez 2, por semillas (n = 5 por condición), IC 95 %
   de Welch y diferencias con el español.
4. Controles de síntesis: orden normal frente a barajado (entrenado así y sonda), Welch por
   semillas; sin entrenar frente al azar (binomial exacta).
5. Curvas: área bajo la curva de validación, lectura − oráculo, Welch por semillas.
6. Por palabra: Spearman de la distancia de reparación con el acierto, IC 95 % por bootstrap.

Uso: TINYSPEAK_WORKSPACE=corridas/EXP-002 .venv/bin/python scripts/analyze_statistics.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.glmm import BinomialGlmm, lrt  # noqa: E402
from workspace import experiment_id, records_root  # noqa: E402

LANGS = ("es", "fr", "en")
PERM = 20_000
SEED = 0


def reports(cond, lang):
    return [json.loads((d / "test_report.json").read_text())
            for d in sorted((records_root() / "reader" / cond / lang).glob("s*"))]


def word_table(reps):
    """Palabras × semillas: aciertos k y series n (eval_draws) por palabra."""
    ids = [w["word_id"] for w in reps[0]["test"]["per_word"]]
    info = {w["word_id"]: w for w in reps[0]["test"]["per_word"]}
    acc = np.array([[{w["word_id"]: w["judge_acc"] for w in r["test"]["per_word"]}[i] for i in ids] for r in reps])
    draws = [int(r.get("eval_draws", 1)) for r in reps]
    return ids, info, acc, draws


def holm(ps: dict[str, float]) -> dict[str, float]:
    keys = sorted(ps, key=ps.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def perm_signflip(d, rng):
    obs = d.mean()
    s = rng.choice([-1.0, 1.0], size=(PERM, len(d)))
    null = (s * d).mean(1)
    return float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (PERM + 1))


def perm_two_sample(a, b, rng):
    obs = a.mean() - b.mean()
    pool = np.r_[a, b]
    cnt = 0
    for _ in range(PERM):
        rng.shuffle(pool)
        cnt += abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs) - 1e-12
    return float((cnt + 1) / (PERM + 1))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se > 0 else np.inf
    d = a.mean() - b.mean()
    t = stats.t.ppf(0.975, df) if np.isfinite(df) else 1.959964
    p = float(2 * stats.t.sf(abs(d / se), df)) if se > 0 else 0.0
    return {"diff": float(d), "ci95": [float(d - t * se), float(d + t * se)], "t": float(d / se) if se > 0 else None,
            "df": float(df), "p": p, "n": [len(a), len(b)]}


def cohen_h(p1, p2):
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def glmm_part():
    import pandas as pd
    import patsy

    judge = {l: {w: v["accuracy"] for w, v in json.loads(
        (records_root() / "judges" / "words_eq3" / l / "s0" / "test_report.json").read_text())["per_class"].items()}
        for l in LANGS}
    rows = []
    for cond in ("oraculo", "lectura"):
        for l in LANGS:
            reps = reports(cond, l)
            ids, info, acc, draws = word_table(reps)
            for s, r in enumerate(reps):
                for j, wid in enumerate(ids):
                    n = draws[s]
                    rows.append({"k": int(round(acc[s, j] * n)), "n": n, "lang": l, "cond": cond,
                                 "run": f"{l}:{cond}:s{r['seed']}", "word": f"{l}:{wid}",
                                 "n_letters": info[wid]["n_letters"], "distance": info[wid]["repair_distance"],
                                 "judge_word": judge[l].get(wid, np.nan)})
    df = pd.DataFrame(rows)
    assert df["judge_word"].notna().all()
    df["lang"] = pd.Categorical(df["lang"], LANGS)
    df["cond"] = pd.Categorical(df["cond"], ["oraculo", "lectura"])
    for c in ("n_letters", "distance", "judge_word"):
        df[c + "_z"] = (df[c] - df[c].mean()) / df[c].std()
    groups = {"palabra": df["word"].to_numpy(), "corrida": df["run"].to_numpy()}
    rhs = {
        "completo": "C(lang) * C(cond) + n_letters_z + distance_z + judge_word_z",
        "sin_interaccion": "C(lang) + C(cond) + n_letters_z + distance_z + judge_word_z",
        "sin_covariables": "C(lang) * C(cond)",
        "sin_covariables_sin_interaccion": "C(lang) + C(cond)",
    }
    fits = {}
    for key, f in rhs.items():
        X = patsy.dmatrix(f, df, return_type="dataframe")
        fits[key] = BinomialGlmm(df["k"], df["n"], X.to_numpy(), groups, list(X.columns)).fit()
        print(key, "logL", round(fits[key].loglik, 2), fits[key].sigma, flush=True)

    def contrast(fit, a, b):
        i, j = fit.names.index(a), fit.names.index(b)
        d = fit.beta[i] - fit.beta[j]
        se = np.sqrt(fit.cov[i, i] + fit.cov[j, j] - 2 * fit.cov[i, j])
        return {"coef": float(d), "se": float(se), "z": float(d / se), "p": float(2 * stats.norm.sf(abs(d / se))),
                "odds_ratio": float(np.exp(d)), "or_ci95": [float(np.exp(d - 1.959964 * se)), float(np.exp(d + 1.959964 * se))]}

    fr, en = "C(lang)[T.fr]:C(cond)[T.lectura]", "C(lang)[T.en]:C(cond)[T.lectura]"
    out = {"formula": "acierto ~ idioma × condición + n_letras + distancia + juez_palabra + (1|palabra) + (1|corrida)",
           "metodo": "máxima verosimilitud, aproximación de Laplace (utils/glmm.py)",
           "n_filas_palabra_x_corrida": int(len(df)), "n_series": int(df["n"].sum()),
           "n_palabras": int(df["word"].nunique()), "n_corridas": int(df["run"].nunique()),
           "covariables_estandarizadas": True}
    for key in ("completo", "sin_covariables"):
        f = fits[key]
        out[key] = {"loglik": f.loglik, "converged": f.converged, "sd_aleatorios": f.sigma, "fijos": f.table(),
                    "en_menos_fr_x_lectura": contrast(f, en, fr)}
    out["lrt_interaccion"] = lrt(fits["completo"], fits["sin_interaccion"], 2)
    out["lrt_interaccion_sin_covariables"] = lrt(fits["sin_covariables"], fits["sin_covariables_sin_interaccion"], 2)
    return out


def main():
    from utils.provenance import git_info

    rng = np.random.default_rng(SEED)
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "scripts/analyze_statistics.py",
           "commit": git_info(ROOT)["commit"], "experiment": experiment_id(), "permutaciones": PERM,
           "nota": "Análisis posterior a la corrida: lee sus informes, no cambia sus cifras."}

    # 2. Efecto ortográfico por palabra
    per_lang = {}
    for l in LANGS:
        _, _, a, _ = word_table(reports("lectura", l))
        _, _, b, _ = word_table(reports("oraculo", l))
        per_lang[l] = {"diff": (a - b).mean(0), "lect": a.mean(), "orac": b.mean()}
    tests, ps = {}, {}
    for l in LANGS:
        d = per_lang[l]["diff"]
        ps[l] = perm_signflip(d, rng)
        tests[l] = {"contraste": f"lectura − oráculo ({l})", "valor": float(d.mean()), "p": ps[l],
                    "h_cohen": cohen_h(per_lang[l]["lect"], per_lang[l]["orac"]),
                    "palabras_que_pierden": int((d < 0).sum()), "palabras_que_ganan": int((d > 0).sum())}
    for a, b in (("fr", "es"), ("en", "es"), ("en", "fr")):
        k = f"{a}_menos_{b}"
        ps[k] = perm_two_sample(per_lang[a]["diff"], per_lang[b]["diff"], rng)
        tests[k] = {"contraste": f"efecto {a} − efecto {b}", "valor": float(per_lang[a]["diff"].mean() - per_lang[b]["diff"].mean()),
                    "p": ps[k]}
    for k, v in holm(ps).items():
        tests[k]["p_holm"] = v
    out["efecto_ortografico_pruebas"] = {"unidad": "palabra (promedio de 5 semillas)", "n_palabras": 200,
                                         "metodo": "permutación (cambio de signo dentro de idioma; etiqueta de idioma entre idiomas), dos colas, Holm sobre 6",
                                         "contrastes": tests}

    # 3. Juez independiente (por semillas)
    ind = {}
    for l in LANGS:
        rep = json.loads((records_root() / "reader" / "independent_judge" / f"{l}.json").read_text())
        c = rep["conditions"]
        lect = [r["judge2_acc"] for r in c["lectura"]["runs"]]
        orac = [r["judge2_acc"] for r in c["oraculo"]["runs"]]
        ind[l] = {"lectura": lect, "oraculo": orac, "efecto": welch(lect, orac)}
    for a in ("fr", "en"):
        da = np.array(ind[a]["lectura"]) - np.array(ind[a]["oraculo"]).mean()
        de = np.array(ind["es"]["lectura"]) - np.array(ind["es"]["oraculo"]).mean()
        ind[f"{a}_menos_es"] = {"valor": float(ind[a]["efecto"]["diff"] - ind["es"]["efecto"]["diff"]),
                                "aprox": welch(da, de),
                                "nota": "lectura por semilla menos la media del oráculo del idioma; IC aproximado"}
    out["juez_independiente"] = ind

    # 4. Controles de síntesis
    probe = json.loads((records_root() / "reader" / "order_probe" / "summary.json").read_text())["languages"]
    ctrl = {}
    for l in LANGS:
        ctrl[l] = {}
        for cond in ("oraculo", "lectura"):
            normal = [json.loads(json.dumps(r["test"]["judge_acc"])) for r in reports(cond, l)]
            barajado = [r["test"]["judge_acc"] for r in reports(f"{cond}_barajado", l)]
            sonda = [s["barajado"] for s in probe[l][cond]["per_seed"]]
            sin = reports(f"{cond}_sin_entrenar", l)
            k = sum(int(round(r["test"]["judge_acc"] * 200 * int(r.get("eval_draws", 1)))) for r in sin)
            n = sum(200 * int(r.get("eval_draws", 1)) for r in sin)
            ctrl[l][cond] = {"normal_menos_barajado": welch(normal, barajado), "normal_menos_sonda": welch(normal, sonda),
                             "sin_entrenar_vs_azar": {"aciertos": k, "series": n, "tasa": k / n, "azar": 1 / 200,
                                                      "p_binomial": float(stats.binomtest(k, n, 1 / 200).pvalue)}}
    out["controles_sintesis"] = ctrl

    # 5. Curvas: AUC de validación
    auc = {}
    for l in LANGS:
        def aucs(cond):
            res = []
            for d in sorted((records_root() / "reader" / cond / l).glob("s*")):
                h = [json.loads(x)["val_judge_acc"] for x in (d / "history.jsonl").read_text().splitlines() if x.strip()]
                res.append(float(np.mean(h)))
            return res
        auc[l] = {"lectura_menos_oraculo": welch(aucs("lectura"), aucs("oraculo"))}
    out["curvas_auc"] = auc

    # 6. Spearman por palabra con IC bootstrap
    sp = {}
    for l in LANGS:
        ids, info, a, _ = word_table(reports("lectura", l))
        acc = a.mean(0)
        dist = np.array([info[i]["repair_distance"] for i in ids])
        rho = stats.spearmanr(dist, acc).statistic
        bs = []
        for _ in range(5000):
            i = rng.integers(len(acc), size=len(acc))
            if np.ptp(dist[i]) and np.ptp(acc[i]):
                bs.append(stats.spearmanr(dist[i], acc[i]).statistic)
        sp[l] = {"rho": float(rho), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                 "p": float(stats.spearmanr(dist, acc).pvalue)}
    out["spearman_distancia"] = sp

    # 1. GLMM (lo más lento, al final)
    out["glmm"] = glmm_part()

    od = records_root() / "estadistica"
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"pruebas": out["efecto_ortografico_pruebas"]["contrastes"],
                      "lrt": out["glmm"]["lrt_interaccion"], "lrt_sin_cov": out["glmm"]["lrt_interaccion_sin_covariables"],
                      "glmm": {k: (v["coef"], v["ci95"], v["p"]) for k, v in out["glmm"]["completo"]["fijos"].items()},
                      "sd": out["glmm"]["completo"]["sd_aleatorios"],
                      "en_fr": out["glmm"]["completo"]["en_menos_fr_x_lectura"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
