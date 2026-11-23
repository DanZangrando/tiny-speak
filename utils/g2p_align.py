"""Alineación letra → {ε, 1, 2 fonemas} por EM (fase F1c).

Modelo tipo m2m-aligner (Jiang, Kondrak & Sherif 2007): probabilidad conjunta θ(g, p) de cada
par (trozo de letras, trozo de fonemas); la palabra es una secuencia de pares que cubre todas
sus letras y todos sus fonemas. EM con forward-backward vectorizado sobre todas las palabras,
varios reinicios con semilla y Viterbi al final.

Nivel letra por defecto (``max_g=1``): cada letra recibe ε, 1 o 2 fonemas; un fonema siempre
sale de alguna letra (no hay fonemas sin letra). ``max_g=2`` permite grafemas de dos letras
(nivel grafema), pensado sólo como comparación.

Representación: un trozo de fonemas es una tupla; ε es la tupla vacía. En texto, ε se escribe
``ε`` y dos fonemas se unen con ``+`` (``x → k+s``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = "ε"


def chunk_str(p: tuple) -> str:
    return "+".join(p) if p else EPS


def parse_chunk(s: str) -> tuple:
    return () if s == EPS else tuple(s.split("+"))


@dataclass
class AlignResult:
    alignments: list  # por palabra: [(trozo_letras:str, trozo_fonemas:tuple), ...] o None
    loglik: float
    theta: dict  # (g, p) -> prob
    restart_logliks: list = field(default_factory=list)
    restart_alignments: list = field(default_factory=list)  # alineaciones de cada reinicio
    best_restart: int = 0
    params: dict = field(default_factory=dict)

    @property
    def n_unaligned(self) -> int:
        return sum(a is None for a in self.alignments)


def _edges(max_g: int, max_p: int, allow_eps: bool):
    return [(a, b) for a in range(1, max_g + 1) for b in range(0 if allow_eps else 1, max_p + 1)]


def _build_keys(words, prons, max_g, max_p, allow_eps):
    """Índice de pares (g, p) y tensor K[w, i, e, j] con el índice del par (o el ficticio 0)."""
    edges = _edges(max_g, max_p, allow_eps)
    key_index = {None: 0}
    keys = [None]
    W = len(words)
    Lmax = max(len(w) for w in words)
    Pmax = max(len(p) for p in prons)
    K = np.zeros((W, Lmax + 1, len(edges), Pmax + 1), dtype=np.int64)
    for w, (letters, ph) in enumerate(zip(words, prons)):
        L, P = len(letters), len(ph)
        for i in range(L):
            for e, (a, b) in enumerate(edges):
                if i + a > L:
                    continue
                g = letters[i:i + a]
                for j in range(P + 1):
                    if j + b > P:
                        continue
                    key = (g, tuple(ph[j:j + b]))
                    idx = key_index.get(key)
                    if idx is None:
                        idx = key_index[key] = len(keys)
                        keys.append(key)
                    K[w, i, e, j] = idx
    return keys, K, edges


def _forward_backward(theta, K, edges, Ls, Ps):
    W, Lp1, _, Pp1 = K.shape
    alpha = np.zeros((W, Lp1, Pp1))
    alpha[:, 0, 0] = 1.0
    for i in range(Lp1 - 1):
        for e, (a, b) in enumerate(edges):
            if i + a >= Lp1:
                continue
            contrib = alpha[:, i, :Pp1 - b] * theta[K[:, i, e, :Pp1 - b]]
            alpha[:, i + a, b:] += contrib
    Z = alpha[np.arange(W), Ls, Ps]
    beta = np.zeros((W, Lp1, Pp1))
    beta[np.arange(W), Ls, Ps] = 1.0
    for i in range(Lp1 - 2, -1, -1):
        for e, (a, b) in enumerate(edges):
            if i + a >= Lp1:
                continue
            beta[:, i, :Pp1 - b] += theta[K[:, i, e, :Pp1 - b]] * beta[:, i + a, b:]
    return alpha, beta, Z


def _expected_counts(theta, K, edges, alpha, beta, Z, n_keys):
    W, Lp1, _, Pp1 = K.shape
    ok = Z > 0
    invZ = np.where(ok, 1.0 / np.where(ok, Z, 1.0), 0.0)
    counts = np.zeros(n_keys)
    for i in range(Lp1 - 1):
        for e, (a, b) in enumerate(edges):
            if i + a >= Lp1:
                continue
            k = K[:, i, e, :Pp1 - b]
            post = alpha[:, i, :Pp1 - b] * theta[k] * beta[:, i + a, b:] * invZ[:, None]
            counts += np.bincount(k.ravel(), weights=post.ravel(), minlength=n_keys)
    counts[0] = 0.0
    return counts


def _viterbi(letters, ph, logt, key_index, edges):
    L, P = len(letters), len(ph)
    best = {(0, 0): (0.0, None)}
    for i in range(L):
        for j in range(P + 1):
            if (i, j) not in best:
                continue
            s0 = best[(i, j)][0]
            for a, b in edges:
                if i + a > L or j + b > P:
                    continue
                key = (letters[i:i + a], tuple(ph[j:j + b]))
                idx = key_index.get(key)
                if idx is None or not np.isfinite(logt[idx]):
                    continue
                s = s0 + logt[idx]
                dst = (i + a, j + b)
                if dst not in best or s > best[dst][0]:
                    best[dst] = (s, (i, j, key))
    if (L, P) not in best:
        return None
    out, st = [], (L, P)
    while st != (0, 0):
        _, back = best[st]
        i, j, key = back
        out.append(key)
        st = (i, j)
    return out[::-1]


def align(words, prons, max_g: int = 1, max_p: int = 2, allow_eps: bool = True, n_iter: int = 50,
          n_restarts: int = 5, seed: int = 0, init_noise: float = 1.0, tol: float = 1e-6) -> AlignResult:
    """Alinea cada palabra (str) con su pronunciación (lista de fonemas) por EM.

    Devuelve las alineaciones de Viterbi del reinicio con mayor log-verosimilitud; las de cada
    reinicio quedan en ``restart_alignments`` para medir su acuerdo.
    """
    words = list(words)
    prons = [list(p) for p in prons]
    keys, K, edges = _build_keys(words, prons, max_g, max_p, allow_eps)
    key_index = {k: i for i, k in enumerate(keys)}
    n_keys = len(keys)
    Ls = np.array([len(w) for w in words])
    Ps = np.array([len(p) for p in prons])
    rng = np.random.default_rng(seed)
    results = []
    for r in range(n_restarts):
        theta = np.exp(rng.normal(0, init_noise, n_keys)) if init_noise > 0 else np.ones(n_keys)
        theta[0] = 0.0
        theta /= theta.sum()
        prev = -np.inf
        for _ in range(n_iter):
            alpha, beta, Z = _forward_backward(theta, K, edges, Ls, Ps)
            ll = float(np.log(Z[Z > 0]).sum())
            counts = _expected_counts(theta, K, edges, alpha, beta, Z, n_keys)
            theta = counts / counts.sum()
            if abs(ll - prev) < tol * max(1.0, abs(ll)):
                break
            prev = ll
        alpha, beta, Z = _forward_backward(theta, K, edges, Ls, Ps)
        ll = float(np.log(Z[Z > 0]).sum())
        with np.errstate(divide="ignore"):
            logt = np.log(theta)
        al = [_viterbi(w, p, logt, key_index, edges) for w, p in zip(words, prons)]
        results.append((ll, theta, al))
    best = int(np.argmax([r[0] for r in results]))
    ll, theta, al = results[best]
    return AlignResult(
        alignments=al, loglik=ll,
        theta={keys[i]: float(theta[i]) for i in range(1, n_keys) if theta[i] > 0},
        restart_logliks=[r[0] for r in results], restart_alignments=[r[2] for r in results],
        best_restart=best,
        params={"max_g": max_g, "max_p": max_p, "allow_eps": allow_eps, "n_iter": n_iter,
                "n_restarts": n_restarts, "seed": seed, "init_noise": init_noise},
    )


def letter_targets(alignment) -> list[str]:
    """Blanco por letra: para nivel letra, una cadena por letra (``k``, ``k+s`` o ``ε``).

    Con grafemas de 2 letras, la primera letra lleva el trozo y la segunda ε (no ocurre con max_g=1).
    """
    out = []
    for g, p in alignment:
        out.append(chunk_str(p))
        out.extend([EPS] * (len(g) - 1))
    return out


def alignment_str(alignment) -> str:
    return "|".join(f"{g}:{chunk_str(p)}" for g, p in alignment)


def parse_alignment(s: str):
    out = []
    for part in s.split("|"):
        g, p = part.split(":", 1)
        out.append((g, parse_chunk(p)))
    return out
