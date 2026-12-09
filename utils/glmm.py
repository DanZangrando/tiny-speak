"""Modelo lineal generalizado mixto binomial (logit) con interceptos aleatorios cruzados, estimado
por máxima verosimilitud con la aproximación de Laplace (lo mismo que glmer de lme4 con nAGQ=1).

statsmodels sólo trae Bayes variacional para estos modelos (BinomialBayesMixedGLM), que con este
diseño no converge: casi todas las palabras se aciertan siempre. Acá se implementa la estimación
clásica con numpy y scipy:

  y_i ~ Binomial(n_i, logit⁻¹(η_i)),   η_i = X_i β + Σ_g σ_g u_{g, j(i)},   u ~ N(0, I)

Para cada (β, σ) se busca el modo de u por Newton (PIRLS) y se aproxima la verosimilitud marginal:

  log L(β, σ) ≈ Σ_i log Bin(y_i | η_i(û)) − ½ ûᵀû − ½ log det(I + Λ Zᵀ W Z Λ)

con Λ = diag(σ_g) por grupo y W = n p (1 − p). β y σ (σ ≥ 0) se optimizan con L-BFGS-B, empezando
desde el ajuste conjunto de β y u (equivalente a nAGQ=0). Los errores estándar de β salen del
hessiano numérico de log L respecto de (β, σ). La prueba de razón de verosimilitudes compara dos
modelos ajustados con el mismo método. Se verifica con datos simulados en tests/test_glmm.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, sparse, special


@dataclass
class GlmmFit:
    names: list[str]
    beta: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    sigma: dict[str, float]
    loglik: float
    converged: bool
    n_obs: int
    n_groups: dict[str, int]

    def table(self) -> dict:
        z = self.beta / self.se
        p = 2 * special.ndtr(-np.abs(z))
        return {n: {"coef": float(b), "se": float(s), "z": float(zz), "p": float(pp),
                    "ci95": [float(b - 1.959964 * s), float(b + 1.959964 * s)],
                    "odds_ratio": float(np.exp(b)),
                    "or_ci95": [float(np.exp(b - 1.959964 * s)), float(np.exp(b + 1.959964 * s))]}
                for n, b, s, zz, pp in zip(self.names, self.beta, self.se, z, p)}


class BinomialGlmm:
    def __init__(self, k, n, X, groups: dict[str, np.ndarray], names: list[str]):
        self.k = np.asarray(k, float)
        self.n = np.asarray(n, float)
        self.X = np.asarray(X, float)
        self.names = list(names)
        self.gnames = list(groups)
        blocks, self.sizes = [], []
        for g in self.gnames:
            codes, uniq = _codes(groups[g])
            self.sizes.append(len(uniq))
            blocks.append(sparse.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)),
                                            shape=(len(codes), len(uniq))))
        self.Z = sparse.hstack(blocks).tocsr()
        self.q = self.Z.shape[1]
        self.gidx = np.repeat(np.arange(len(self.gnames)), self.sizes)
        self.logc = special.gammaln(self.n + 1) - special.gammaln(self.k + 1) - special.gammaln(self.n - self.k + 1)
        self._u = np.zeros(self.q)

    # η y la log-verosimilitud condicional
    def _cond(self, eta):
        return float(np.sum(self.logc + self.k * eta - self.n * np.logaddexp(0, eta)))

    def _mode(self, beta, sig, u0=None, tol=1e-10, iters=100):
        """Modo de u (esférico) para β y σ fijos, por Newton con paso amortiguado."""
        lam = sig[self.gidx]
        ZL = self.Z @ sparse.diags(lam)
        off = self.X @ beta
        u = self._u.copy() if u0 is None else u0.copy()
        def obj(u):
            eta = off + ZL @ u
            return self._cond(eta) - 0.5 * u @ u
        f = obj(u)
        for _ in range(iters):
            eta = off + ZL @ u
            p = special.expit(eta)
            g = ZL.T @ (self.k - self.n * p) - u
            w = self.n * p * (1 - p)
            H = (ZL.T @ sparse.diags(w) @ ZL).toarray() + np.eye(self.q)
            step = np.linalg.solve(H, g)
            t = 1.0
            while True:
                fn = obj(u + t * step)
                if fn >= f - 1e-12 or t < 1e-8:
                    break
                t /= 2
            u = u + t * step
            done = np.max(np.abs(t * step)) < 1e-11 or (abs(fn - f) < tol and np.max(np.abs(t * step)) < 1e-9)
            f = fn
            if done:
                break
        eta = off + ZL @ u
        p = special.expit(eta)
        w = self.n * p * (1 - p)
        H = (ZL.T @ sparse.diags(w) @ ZL).toarray() + np.eye(self.q)
        return u, f, H

    def laplace(self, params):
        p = self.X.shape[1]
        beta, sig = params[:p], np.abs(params[p:])
        u, f, H = self._mode(beta, sig)
        self._u = u
        sign, logdet = np.linalg.slogdet(H)
        return f - 0.5 * logdet

    def _joint_start(self, sig0):
        """β y u conjuntos (nAGQ=0) con σ fijo: punto de partida."""
        p = self.X.shape[1]
        lam = sig0[self.gidx]
        A = sparse.hstack([sparse.csr_matrix(self.X), self.Z @ sparse.diags(lam)]).tocsr()
        th = np.zeros(p + self.q)
        pen = np.r_[np.zeros(p), np.ones(self.q)]
        for _ in range(100):
            eta = A @ th
            pr = special.expit(eta)
            g = A.T @ (self.k - self.n * pr) - pen * th
            H = (A.T @ sparse.diags(self.n * pr * (1 - pr)) @ A).toarray() + np.diag(pen) + 1e-8 * np.eye(len(th))
            step = np.linalg.solve(H, g)
            th = th + step
            if np.max(np.abs(step)) < 1e-8:
                break
        self._u = th[p:]
        return th[:p]

    def fit(self, sigma0=1.0) -> GlmmFit:
        p = self.X.shape[1]
        sig0 = np.full(len(self.gnames), float(sigma0))
        beta0 = self._joint_start(sig0)
        x0 = np.r_[beta0, sig0]
        bounds = [(None, None)] * p + [(0.0, None)] * len(self.gnames)
        # Gradiente por diferencias centrales: con el modo interno resuelto a 1e-11, es estable
        # (las diferencias hacia adelante de scipy, con paso 1e-8, quedan dominadas por ese error).
        def fun(x):
            f0 = -self.laplace(x)
            g = np.zeros_like(x)
            for i in range(len(x)):
                h = 1e-5 * max(1.0, abs(x[i]))
                xp, xm = x.copy(), x.copy()
                xp[i] += h
                xm[i] -= h
                if i >= p and xm[i] < 0:  # σ en el borde: diferencia hacia adelante
                    xm[i] = x[i]
                    g[i] = (-self.laplace(xp) - f0) / h
                else:
                    g[i] = (-self.laplace(xp) + self.laplace(xm)) / (2 * h)
            return f0, g
        res = optimize.minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                                options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-5})
        x = res.x
        ll = self.laplace(x)
        grad_norm = float(np.max(np.abs(fun(x)[1][np.r_[np.ones(p, bool), x[p:] > 1e-3]])))
        Hn = _num_hessian(self.laplace, x, interior=np.r_[np.ones(p, bool), x[p:] > 1e-3])
        free = np.r_[np.ones(p, bool), x[p:] > 1e-3]
        cov = np.full((len(x), len(x)), np.nan)
        cov[np.ix_(free, free)] = np.linalg.inv(-Hn[np.ix_(free, free)])
        cb = cov[:p, :p]
        return GlmmFit(self.names, x[:p], np.sqrt(np.diag(cb)), cb,
                       {g: float(s) for g, s in zip(self.gnames, x[p:])}, float(ll), bool(res.success) and grad_norm < 1e-2,
                       len(self.k), dict(zip(self.gnames, self.sizes)))


def _codes(v):
    uniq, codes = np.unique(np.asarray(v).astype(str), return_inverse=True)
    return codes, uniq


def _num_hessian(f, x, interior, h=1e-3):
    m = len(x)
    H = np.zeros((m, m))
    f0 = f(x)
    E = np.eye(m) * h
    for i in range(m):
        if not interior[i]:
            continue
        for j in range(i, m):
            if not interior[j]:
                continue
            if i == j:
                H[i, i] = (f(x + E[i]) - 2 * f0 + f(x - E[i])) / h**2
            else:
                H[i, j] = H[j, i] = (f(x + E[i] + E[j]) - f(x + E[i] - E[j]) - f(x - E[i] + E[j]) + f(x - E[i] - E[j])) / (4 * h**2)
    return H


def lrt(full: GlmmFit, reduced: GlmmFit, df: int) -> dict:
    from scipy import stats

    chi2 = max(0.0, 2 * (full.loglik - reduced.loglik))
    return {"chi2": float(chi2), "df": int(df), "p": float(stats.chi2.sf(chi2, df))}
