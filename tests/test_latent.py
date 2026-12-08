"""Análisis complementario de espacios latentes: rasgos fonéticos y métricas."""
import numpy as np

from scripts.analyze_latent import edit, knn_shares, mantel
from utils.phon_features import broad_class, feature_distance


def test_rasgos():
    assert feature_distance("p", "b") == 1  # sólo la sonoridad
    assert feature_distance("p", "p") == 0
    assert feature_distance("i", "p") > feature_distance("i", "e")
    assert broad_class("ʃ") == "fricativa" and broad_class("eɪ") == "diptongo"


def test_edicion_y_vecinos():
    assert edit(list("papa"), list("pipa")) == 1 and edit([], list("ab")) == 2
    seqs = [list("pa"), list("pe"), list("ta"), list("te")]
    d = np.array([[0, 1, 5, 5], [1, 0, 5, 5], [5, 5, 0, 1], [5, 5, 1, 0]], float)
    out = knn_shares(d, seqs, k=1)
    assert out["primer_fonema"]["observado"] == 1.0 and out["ultimo_fonema"]["observado"] == 0.0


def test_mantel_detecta_estructura():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 3))
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    r = mantel(d, d, perms=99)
    assert r["rho"] > 0.99 and r["p"] <= 0.02
