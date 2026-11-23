"""Tests de utils/g2p_align.py con corpus de juguete de alineación conocida."""
from utils.g2p_align import EPS, align, alignment_str, letter_targets, parse_alignment

# Corpus español de juguete: h muda, x → k s, el resto uno a uno.
WORDS = ["hola", "taxi", "sala", "tasa", "hilo", "lisa", "axila", "hoja", "ola", "silo", "toxa", "hito",
         "taco", "lata", "oca", "hata"]
PRONS = [["o", "l", "a"], ["t", "a", "k", "s", "i"], ["s", "a", "l", "a"], ["t", "a", "s", "a"],
         ["i", "l", "o"], ["l", "i", "s", "a"], ["a", "k", "s", "i", "l", "a"], ["o", "x", "a"],
         ["o", "l", "a"], ["s", "i", "l", "o"], ["t", "o", "k", "s", "a"], ["i", "t", "o"],
         ["t", "a", "k", "o"], ["l", "a", "t", "a"], ["o", "k", "a"], ["a", "t", "a"]]


def _by_word(res):
    return {w: a for w, a in zip(WORDS, res.alignments)}


def test_x_is_two_phonemes_and_h_is_silent():
    res = align(WORDS, PRONS, n_restarts=3, seed=0)
    al = _by_word(res)
    assert letter_targets(al["taxi"]) == ["t", "a", "k+s", "i"]
    assert letter_targets(al["hola"]) == [EPS, "o", "l", "a"]
    assert letter_targets(al["axila"]) == ["a", "k+s", "i", "l", "a"]
    assert res.n_unaligned == 0


def test_one_to_one_words():
    res = align(WORDS, PRONS, n_restarts=2, seed=1)
    al = _by_word(res)
    assert letter_targets(al["sala"]) == ["s", "a", "l", "a"]


def test_unalignable_word_is_none():
    # 3 letras no alcanzan para 7 fonemas con máximo 2 por letra
    res = align(["abc", "ab"], [list("abcdefg"), ["a", "b"]], n_restarts=1)
    assert res.alignments[0] is None and res.alignments[1] is not None


def test_seed_reproducible_and_restarts_recorded():
    r1 = align(WORDS, PRONS, n_restarts=3, seed=7)
    r2 = align(WORDS, PRONS, n_restarts=3, seed=7)
    assert r1.restart_logliks == r2.restart_logliks
    assert len(r1.restart_alignments) == 3


def test_alignment_string_roundtrip():
    res = align(WORDS, PRONS, n_restarts=1)
    a = res.alignments[1]
    assert parse_alignment(alignment_str(a)) == a
