"""Tests de utils/opacity.py con resultados conocidos."""
import math

import numpy as np
import pytest

from utils.opacity import bayes_ceiling, build_table, conditional_entropy, entropy, measure, rule_distance


def al(pairs):
    """[('a','a'), ('x','k s'), ('h','')] → alineación con trozos como tuplas."""
    return [(g, tuple(p.split()) if p else ()) for g, p in pairs]


def test_bijective_mapping_has_zero_entropy():
    words = [al([("a", "a"), ("b", "b")]), al([("b", "b"), ("a", "a")]), al([("c", "k")])] * 10
    t = build_table(words)
    assert conditional_entropy(t, "plugin") == 0.0
    assert conditional_entropy(t, "miller_madow") == 0.0  # K_g = 1 → sin corrección
    assert bayes_ceiling(t) == 1.0


def test_fifty_fifty_is_one_bit():
    words = [al([("c", "k")]), al([("c", "s")])] * 50
    assert conditional_entropy(build_table(words), "plugin") == pytest.approx(1.0)
    assert bayes_ceiling(build_table(words)) == pytest.approx(0.5)


def test_bayes_ceiling_weighted_by_letter_frequency():
    # letra a (3/4 de los tokens) siempre a; letra c (1/4) mitad k mitad s → 3/4·1 + 1/4·1/2
    words = [al([("a", "a"), ("a", "a"), ("a", "a"), ("c", "k")]),
             al([("a", "a"), ("a", "a"), ("a", "a"), ("c", "s")])]
    assert bayes_ceiling(build_table(words)) == pytest.approx(0.875)
    # H(P|G) = 1/4 · 1 bit
    assert conditional_entropy(build_table(words), "plugin") == pytest.approx(0.25)


def test_miller_madow_correction():
    c = {"k": 5, "s": 5}
    assert entropy(c, "plugin") == pytest.approx(1.0)
    assert entropy(c, "miller_madow") == pytest.approx(1.0 + 1 / (2 * 10 * math.log(2)))


def test_measure_ci_contains_value_and_order():
    rng = np.random.default_rng(0)
    transparent = [al([("a", "a"), ("b", "b")]) for _ in range(100)]
    opaque = [al([("a", "a" if rng.random() < .5 else "e"), ("b", "b")]) for _ in range(100)]
    mt = measure(transparent, weights=np.ones(100), B=100, seed=0, contexts=(1,))
    mo = measure(opaque, weights=np.ones(100), B=100, seed=0, contexts=(1,))
    assert mt["H_PG"]["type"]["value"] == 0.0
    lo, hi = mo["H_PG"]["type"]["ci"]
    assert lo <= mo["H_PG"]["type"]["value"] <= hi
    assert 0.4 < mo["H_PG"]["type"]["value"] < 0.6  # 1 bit en la mitad de las letras
    assert mo["complexity"]["pct_words_equal_length"] == 100.0


def test_context_resolves_ambiguity():
    # c → s antes de e, c → k antes de a: H(P|G)=1 bit en c, H(P|G,±1)=0
    words = [al([("c", "s"), ("e", "e")]), al([("c", "k"), ("a", "a")])] * 20
    assert conditional_entropy(build_table(words), "plugin") == pytest.approx(0.5)
    assert conditional_entropy(build_table(words, context=1), "plugin") == 0.0


def test_rule_distance():
    train = [al([("c", "k"), ("a", "a")])] * 3 + [al([("c", "s"), ("e", "e")])]
    r = rule_distance(train, [("ce", ["s", "e"]), ("ca", ["k", "a"])])
    assert r["pct_words_exact"] == 50.0 and r["mean_distance"] == 0.5
