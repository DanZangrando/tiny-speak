"""Opacidad ortográfica medida desde las alineaciones (fase F1e, nodo ``t_opacity``).

Principal: H(P|G) = Σ_g p(g)·H(P|G=g) en bits, dirección lectura, sobre pares (letra, trozo de
fonemas) de la alineación (el trozo puede ser ε, un fonema o dos, ``k+s``).

- Ponderación por **tipo** (cada palabra cuenta una vez) y por **token** (cada palabra pesa por
  su frecuencia; los conteos se reescalan para que el total de letras sea el mismo que por tipo,
  así la corrección de Miller–Madow usa un N comparable).
- Estimador de Miller–Madow: H_plugin + (K_g − 1)/(2·n_g·ln 2) por letra, con K_g los trozos
  observados de la letra g y n_g sus ocurrencias.
- IC 95 % por bootstrap sobre palabras (percentiles); en cada réplica se remuestrean palabras
  hasta juntar ``equal_tokens`` letras, para que todos los idiomas tengan el mismo número de
  tokens (el sesgo del estimador depende de N).
- Techo de Bayes del speller puntual: Σ_g p(g)·max_p p(p|g).
- H(P | G, contexto ±k): la letra con k letras a cada lado (``#`` en los bordes).
- H(G|P) (escritura): letra dada el trozo de fonemas, sobre los mismos pares.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

from utils.g2p_align import chunk_str

LN2 = np.log(2.0)


# ---------------------------------------------------------------------------
# Entropías sobre tablas de conteo
# ---------------------------------------------------------------------------
def entropy(counts, estimator: str = "miller_madow") -> float:
    """Entropía en bits de un vector/Counter de conteos."""
    c = np.asarray(list(counts.values()) if isinstance(counts, dict) else counts, dtype=float)
    c = c[c > 0]
    n = c.sum()
    if n == 0:
        return 0.0
    p = c / n
    h = float(-(p * np.log2(p)).sum())
    if estimator == "miller_madow":
        h += (len(c) - 1) / (2 * n * LN2)
    return h


def conditional_entropy(table: dict, estimator: str = "miller_madow") -> float:
    """H(Y|X) = Σ_x p(x)·H(Y|X=x) con ``table[x] = Counter(y)``."""
    N = sum(sum(c.values()) for c in table.values())
    if N == 0:
        return 0.0
    return float(sum(sum(c.values()) / N * entropy(c, estimator) for c in table.values()))


def bayes_ceiling(table: dict) -> float:
    """Σ_x p(x)·max_y p(y|x): exactitud máxima de un predictor que sólo ve x."""
    N = sum(sum(c.values()) for c in table.values())
    return float(sum(max(c.values()) for c in table.values() if c) / N) if N else 0.0


# ---------------------------------------------------------------------------
# Pares a partir de alineaciones
# ---------------------------------------------------------------------------
def word_pairs(alignment, context: int = 0, direction: str = "read"):
    """Pares (condición, resultado) de una palabra alineada a nivel letra.

    direction="read": condición = letra (con contexto ±k), resultado = trozo de fonemas.
    direction="write": condición = trozo de fonemas, resultado = letra.
    """
    letters = [g for g, _ in alignment]
    chunks = [chunk_str(p) for _, p in alignment]
    out = []
    padded = ["#"] * context + letters + ["#"] * context
    for i, (g, ch) in enumerate(zip(letters, chunks)):
        if direction == "write":
            out.append((ch, g))
            continue
        if context:
            left = "".join(padded[i:i + context])
            right = "".join(padded[i + context + 1:i + 2 * context + 1])
            cond = f"{left}_{g}_{right}"
        else:
            cond = g
        out.append((cond, ch))
    return out


def build_table(alignments, weights=None, context: int = 0, direction: str = "read") -> dict:
    table = defaultdict(Counter)
    for k, al in enumerate(alignments):
        w = 1.0 if weights is None else float(weights[k])
        for cond, out in word_pairs(al, context, direction):
            table[cond][out] += w
    return table


class _PairMatrix:
    """Matriz palabras × pares (dispersa) para bootstrap vectorizado."""

    def __init__(self, alignments, context=0, direction="read"):
        idx = {}
        cond_of = []
        rows, cols = [], []
        for w, al in enumerate(alignments):
            for pair in word_pairs(al, context, direction):
                j = idx.get(pair)
                if j is None:
                    j = idx[pair] = len(cond_of)
                    cond_of.append(pair[0])
                rows.append(w)
                cols.append(j)
        conds = {c: i for i, c in enumerate(dict.fromkeys(cond_of))}
        self.cond_idx = np.array([conds[c] for c in cond_of])
        self.n_cond = len(conds)
        # ordenar columnas por condición para usar reduceat
        order = np.argsort(self.cond_idx, kind="stable")
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        self.cond_sorted = self.cond_idx[order]
        self.starts = np.flatnonzero(np.r_[True, np.diff(self.cond_sorted) != 0])
        cols = inv[np.array(cols, dtype=np.int64)] if cols else np.array([], dtype=np.int64)
        self.M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                   shape=(len(alignments), len(cond_of)))

    def stats(self, C, estimator="miller_madow"):
        """C: (B × J) conteos ordenados por condición → (H(P|G), techo de Bayes) por fila."""
        C = np.asarray(C, dtype=float)
        n_g = np.add.reduceat(C, self.starts, axis=1)          # B × G
        N = n_g.sum(axis=1)
        n_g_j = n_g[:, self.cond_sorted]                         # B × J
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(C > 0, C * np.log2(np.where(C > 0, C, 1) / np.where(n_g_j > 0, n_g_j, 1)), 0.0)
        H = -term.sum(axis=1) / N
        if estimator == "miller_madow":
            K_g = np.add.reduceat((C > 0).astype(float), self.starts, axis=1)
            H = H + np.where(K_g > 0, K_g - 1, 0).sum(axis=1) / (2 * N * LN2)
        bayes = np.maximum.reduceat(C, self.starts, axis=1).sum(axis=1) / N
        return H, bayes


def _bootstrap_weights(n_letters, B, equal_tokens, rng):
    """Matriz B × W de cuántas veces entra cada palabra en cada réplica."""
    W = len(n_letters)
    out = np.zeros((B, W))
    total = n_letters.sum()
    target = equal_tokens or total
    mean_len = n_letters.mean()
    for b in range(B):
        if equal_tokens is None:
            idx = rng.integers(0, W, W)
        else:
            m = int(target / mean_len * 1.3) + 10
            idx = rng.integers(0, W, m)
            cs = np.cumsum(n_letters[idx])
            while cs[-1] < target:
                extra = rng.integers(0, W, m)
                idx = np.r_[idx, extra]
                cs = np.cumsum(n_letters[idx])
            idx = idx[:int(np.searchsorted(cs, target)) + 1]
        out[b] = np.bincount(idx, minlength=W)
    return out


def _shifted_ci(value, reps, alpha: float = 0.05) -> list:
    """IC percentil desplazado por el sesgo del bootstrap: value + (percentil − media de réplicas).

    Remuestrear palabras con reposición repite palabras y baja el número de trozos distintos, así
    que la entropía de las réplicas queda sesgada hacia abajo (y más con tokens igualados, que usa
    menos letras). El desplazamiento centra el intervalo en la estimación con todos los datos.
    """
    reps = np.asarray(reps, dtype=float)
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    shift = float(value) - float(reps.mean())
    return [float(lo + shift), float(hi + shift)]


def _estimate(alignments, weights, context, direction, estimator, B, equal_tokens, rng, batch=250):
    pm = _PairMatrix(alignments, context, direction)
    n_letters = np.array([len(a) for a in alignments], dtype=float)
    w_tok = None
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        # reescalar para que el total de letras ponderadas sea igual al de tipos
        w_tok = w * n_letters.sum() / (w * n_letters).sum()
    res = {}
    for kind, wv in (("type", None), ("token", w_tok)):
        if kind == "token" and wv is None:
            continue
        base = np.ones(len(alignments)) if wv is None else wv
        H0, bayes0 = pm.stats((pm.M.T @ base)[None, :], estimator)
        Hs, bs = [], []
        if B:
            for start in range(0, B, batch):
                nb = min(batch, B - start)
                Wb = _bootstrap_weights(n_letters, nb, equal_tokens, rng) * base[None, :]
                if equal_tokens is not None and wv is not None:
                    # mismo número de letras ponderadas que de tokens pedidos
                    tot = Wb @ n_letters
                    Wb *= (equal_tokens / tot)[:, None]
                C = np.asarray((pm.M.T @ Wb.T).T)
                h, bb = pm.stats(C, estimator)
                Hs.append(h)
                bs.append(bb)
        Hs = np.concatenate(Hs) if Hs else np.array([H0[0]])
        bs = np.concatenate(bs) if bs else np.array([bayes0[0]])
        res[kind] = {
            "value": float(H0[0]),
            "value_eq": float(Hs.mean()),
            "ci": _shifted_ci(H0[0], Hs),
            "ci_percentile_raw": [float(np.percentile(Hs, 2.5)), float(np.percentile(Hs, 97.5))],
            "sd": float(Hs.std(ddof=1)) if len(Hs) > 1 else 0.0,
            "bayes": {"value": float(bayes0[0]), "ci": _shifted_ci(bayes0[0], bs)},
        }
    return res


def complexity(alignments, words=None) -> dict:
    letters, phon = Counter(), Counter()
    n_tok = n_eps = n_two = n_equal = 0
    for al in alignments:
        nl = len(al)
        npn = sum(len(p) for _, p in al)
        n_equal += nl == npn
        for g, p in al:
            letters[g] += 1
            n_tok += 1
            n_eps += len(p) == 0
            n_two += len(p) >= 2
            for x in p:
                phon[x] += 1
    W = len(alignments)
    return {
        "n_letter_types": len(letters),
        "n_phoneme_types": len(phon),
        "pct_letters_eps": 100.0 * n_eps / n_tok,
        "pct_letters_two_phonemes": 100.0 * n_two / n_tok,
        "pct_words_equal_length": 100.0 * n_equal / W,
        "mean_letters": n_tok / W,
        "mean_phonemes": sum(phon.values()) / W,
    }


def per_letter(alignments, estimator="miller_madow", top: int = 5) -> list:
    table = build_table(alignments)
    N = sum(sum(c.values()) for c in table.values())
    out = []
    for g, c in sorted(table.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        out.append({
            "letter": g, "n": int(n), "p": n / N, "H": entropy(c, estimator),
            "top": [{"phoneme": k, "p": v / n} for k, v in c.most_common(top)],
            "counts": {k: int(v) for k, v in c.most_common()},
        })
    return out


def measure(alignments, weights=None, B: int = 2000, seed: int = 0, equal_tokens: int | None = None,
            estimator: str = "miller_madow", contexts=(1, 2)) -> dict:
    """Todas las medidas de opacidad sobre un conjunto de palabras alineadas (nivel letra).

    ``alignments``: lista de alineaciones [(letra, trozo_fonemas), ...] (sin None).
    ``weights``: frecuencia de cada palabra (para la ponderación por token), opcional.
    ``equal_tokens``: letras por réplica del bootstrap (igualar entre idiomas); None = remuestreo simple.
    """
    rng = np.random.default_rng(seed)
    main = _estimate(alignments, weights, 0, "read", estimator, B, equal_tokens, rng)
    out = {
        "H_PG": {k: {kk: v[kk] for kk in ("value", "value_eq", "ci", "ci_percentile_raw", "sd")}
                 for k, v in main.items()},
        "bayes_ceiling": main["type"]["bayes"],
        "bayes_ceiling_token": main["token"]["bayes"] if "token" in main else None,
    }
    gp = _estimate(alignments, None, 0, "write", estimator, B, equal_tokens, rng)
    out["H_GP"] = {k: {kk: v[kk] for kk in ("value", "value_eq", "ci", "ci_percentile_raw", "sd")}
                   for k, v in gp.items()}
    for k in contexts:
        r = _estimate(alignments, None, k, "read", estimator, B, equal_tokens, rng)
        out[f"H_PG_ctx{k}"] = {kk: r["type"][kk] for kk in ("value", "value_eq", "ci", "ci_percentile_raw", "sd")}
        out[f"bayes_ceiling_ctx{k}"] = r["type"]["bayes"]
    out["complexity"] = complexity(alignments)
    out["n_words"] = len(alignments)
    out["n_letter_tokens"] = int(sum(len(a) for a in alignments))
    out["per_letter"] = per_letter(alignments, estimator)
    return out


def rule_reading(train_alignments, words) -> dict:
    """Pronunciación "por regla" (S0 ideal): cada letra → su trozo más frecuente en train.

    Devuelve {palabra: [fonemas]}; una letra que no aparece en train da '?'.
    """
    table = build_table(train_alignments)
    best = {g: c.most_common(1)[0][0] for g, c in table.items()}
    out = {}
    for w in words:
        ph = []
        for ch in w:
            b = best.get(ch, "?")
            if b != "ε":
                ph.extend(b.split("+"))
        out[w] = ph
    return out


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def rule_distance(train_alignments, entries) -> dict:
    """Distancia de edición fonémica entre la lectura por regla y la real (predictor de H2)."""
    rr = rule_reading(train_alignments, [w for w, _ in entries])
    d = np.array([edit_distance(rr[w], ph) for w, ph in entries], dtype=float)
    n = np.array([len(ph) for _, ph in entries], dtype=float)
    return {"mean_distance": float(d.mean()), "mean_normalized": float((d / n).mean()),
            "pct_words_exact": float(100 * (d == 0).mean()), "n_words": len(entries)}
