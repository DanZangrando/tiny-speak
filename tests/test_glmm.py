"""El GLMM por Laplace (utils/glmm.py) recupera los parámetros de datos simulados con la misma
estructura que el análisis: interceptos aleatorios cruzados de palabra y de corrida."""
import numpy as np

from utils.glmm import BinomialGlmm, lrt


def simulate(rng, beta, s_word=1.5, s_run=0.3, W=150, R=12, n=5):
    word = np.repeat(np.arange(W), R)
    run = np.tile(np.arange(R), W)
    x = rng.normal(size=W)[word]
    g = (run % 2).astype(float)
    X = np.column_stack([np.ones_like(x), x, g])
    eta = X @ beta + s_word * rng.normal(size=W)[word] + s_run * rng.normal(size=R)[run]
    k = rng.binomial(n, 1 / (1 + np.exp(-eta)))
    return k, np.full(len(k), n), X, {"palabra": word, "corrida": run}


def test_recupera_parametros():
    rng = np.random.default_rng(1)
    beta = np.array([1.0, 0.8, -1.2])
    k, n, X, groups = simulate(rng, beta)
    fit = BinomialGlmm(k, n, X, groups, ["b0", "x", "g"]).fit()
    assert fit.converged
    assert np.all(np.abs(fit.beta - beta) < 3 * fit.se + 0.05)
    assert 1.1 < fit.sigma["palabra"] < 2.0
    assert fit.sigma["corrida"] < 0.8


def test_lrt_detecta_el_efecto_y_no_el_nulo():
    rng = np.random.default_rng(2)
    k, n, X, groups = simulate(rng, np.array([1.0, 0.8, -1.2]))
    full = BinomialGlmm(k, n, X, groups, ["b0", "x", "g"]).fit()
    red = BinomialGlmm(k, n, X[:, :2], groups, ["b0", "x"]).fit()
    assert lrt(full, red, 1)["p"] < 0.01
    k0, n0, X0, g0 = simulate(rng, np.array([1.0, 0.8, 0.0]))
    full0 = BinomialGlmm(k0, n0, X0, g0, ["b0", "x", "g"]).fit()
    red0 = BinomialGlmm(k0, n0, X0[:, :2], g0, ["b0", "x"]).fit()
    assert full0.loglik >= red0.loglik - 1e-6
