"""Tests de utils/ipa.py: normalización fonémica y descartes (sin web; espeak-ng por ctypes)."""

import pytest

from utils import ipa

HAS_ESPEAK = True
try:
    ipa.espeak_version()
except OSError:
    HAS_ESPEAK = False
needs_espeak = pytest.mark.skipif(not HAS_ESPEAK, reason="libespeak-ng.so.1 no está")


def norm(raw, lang, word=""):
    return ipa.normalize(ipa.split_raw(raw), lang, word)


def test_es_ll_jj_between_vowels_to_palatal():
    ph, d = norm("k_ˈa_j_j_e", "es", "calle")
    assert d is None and ph == ["k", "a", "ʝ", "e"]


def test_es_allophones_to_phonemes():
    ph, d = norm("b_ˈe_ɾ_ð_e", "es", "verde")
    assert ph == ["b", "e", "ɾ", "d", "e"]
    ph, _ = norm("l_ˈa_ɣ_o", "es", "lago")
    assert ph == ["l", "a", "ɡ", "o"]
    ph, _ = norm("t_ˈɛ_ŋ_ɡ_o", "es", "tengo")
    assert ph == ["t", "e", "n", "ɡ", "o"]


def test_es_diphthongs_and_final_j():
    assert norm("ˈaɪ", "es", "hay")[0] == ["a", "i"]
    assert norm("m_ˈu_j", "es", "muy")[0] == ["m", "u", "i"]


def test_stress_removed_and_ascii_g():
    ph, _ = norm("ɡ_ˈa_t_o", "es", "gato")
    assert "ˈ" not in "".join(ph)
    assert norm("g_a", "es")[0][0] == "ɡ"


def test_language_switch_discarded():
    ph, d = norm("(en)_w_ˈiː_k_ˈɛ_n_d_(fr)", "fr", "weekend")
    assert d == "cambio_de_idioma" and ph == []


def test_out_of_inventory_discarded():
    _, d = norm("ʃ_ˈo_w", "es", "show")
    assert d is not None and d.startswith("fuera_de_inventario")


def test_fr_nj_only_with_gn():
    assert norm("a_n_j_ˈo", "fr", "agneau")[0] == ["a", "ɲ", "o"]
    assert norm("p_a_n_j_ˈe", "fr", "panier")[0] == ["p", "a", "n", "j", "e"]


def test_fr_liaison_mark_stripped():
    assert norm("l_ˈe-", "fr", "les")[0] == ["l", "e"]


def test_en_flap_follows_letter():
    assert norm("b_ˈʌ_ɾ_ɚ", "en", "butter")[0] == ["b", "ʌ", "t", "ɚ"]
    assert norm("ɹ_ˈaɪ_ɾ_ɚ", "en", "rider")[0] == ["ɹ", "aɪ", "d", "ɚ"]
    assert norm("b_ˈʌ_ʔ_n̩", "en", "button")[0] == ["b", "ʌ", "t", "ə", "n"]


def test_en_rhotic_split_and_length():
    assert norm("p_ˈɑːɹ_ɾ_i", "en", "party")[0] == ["p", "ɑ", "ɹ", "t", "i"]
    assert norm("l_ˈɪ_ɾ_əl", "en", "little")[0] == ["l", "ɪ", "t", "ə", "l"]
    assert norm("b_ˈɜː_d", "en", "bird")[0] == ["b", "ɝ", "d"]


def test_valid_spelling():
    assert ipa.is_valid_spelling("niño", "es")
    assert not ipa.is_valid_spelling("niño", "en")
    assert not ipa.is_valid_spelling("l'eau", "fr")
    assert not ipa.is_valid_spelling("a", "es")
    assert not ipa.is_valid_spelling("week-end", "fr")
    assert not ipa.is_valid_spelling("mp3", "en")


@needs_espeak
def test_transcribe_calle_end_to_end():
    r = ipa.transcribe("calle", "es")
    assert r.ok and r.phonemes == ["k", "a", "ʝ", "e"]


@needs_espeak
def test_transcribe_loanword_with_switch_is_discarded():
    assert ipa.transcribe("parking", "fr").discard == "cambio_de_idioma"
