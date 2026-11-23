"""Tests de utils/piper_synth.py sin modelos ni GPU (alineaciones armadas a mano)."""
import json

import numpy as np
import pytest

from utils.piper_synth import (
    AlignmentMismatch, Cut, VoiceEntry, default_stress_index, estimate_snr_db, extract_cut, gender_from_f0,
    group_alignment, is_stop, merge_codepoint_durations, phone_class, piper_units, plan_cuts,
    quality_metrics, quality_verdict, sample_variations, stress_index_from_espeak, to_piper_text, voices_for,
)

SR = 1000  # 1 muestra = 1 ms, para leer los números directo


# ---------------------------------------------------------------- agrupación


def test_group_simple_with_bos_eos():
    syms = [("^", 50), ("k", 30), ("a", 80), ("s", 70), ("a", 90), ("$", 40)]
    g = group_alignment(syms, ["k", "a", "s", "a"])
    assert g.lead_end == 50
    assert g.segments == [("k", 50, 80), ("a", 80, 160), ("s", 160, 230), ("a", 230, 320)]
    assert g.trail_start == 320 and g.n_samples == 360


def test_group_multicodepoint_and_stress_goes_to_vowel():
    # chancho con acento: tʃ ˈa n tʃ o; tʃ viene partido en t + ʃ
    syms = [("^", 10), ("t", 20), ("ʃ", 40), ("ˈ", 12), ("a", 60), ("n", 50), ("t", 15), ("ʃ", 45), ("o", 70), ("$", 30)]
    g = group_alignment(syms, ["tʃ", "a", "n", "tʃ", "o"])
    assert g.segments[0] == ("tʃ", 10, 70)
    # el acento (12) suma a la vocal: empieza donde terminó tʃ y dura 12 + 60
    assert g.segments[1] == ("a", 70, 142)
    assert g.segments[3] == ("tʃ", 192, 252)
    assert g.trail_start == 322


def test_group_mismatch_raises():
    with pytest.raises(AlignmentMismatch):
        group_alignment([("^", 1), ("k", 1), ("o", 1), ("$", 1)], ["k", "a"])
    with pytest.raises(AlignmentMismatch):
        group_alignment([("^", 1), ("k", 1), ("a", 1), ("s", 1), ("$", 1)], ["k", "a"])


def test_piper_units_g_fallback_and_missing():
    id_map = {"ɡ": [1], "a": [2], "t": [3], "o": [4]}
    assert piper_units(["g", "a", "t", "o"], id_map) == ["ɡ", "a", "t", "o"]
    assert piper_units(["ɝ"], {"ɜ": [5], "ː": [6]}) == ["ɜː"]
    with pytest.raises(ValueError):
        piper_units(["x"], id_map)


def test_to_piper_text_stress():
    assert to_piper_text(["k", "a", "s", "a"], 1) == "[[kˈasa]]"
    assert to_piper_text(["k", "a", "s", "a"]) == "[[kasa]]"


# ---------------------------------------------------------------- acento


def test_stress_from_espeak_by_vowel_count():
    assert stress_index_from_espeak("kˈeso", ["k", "e", "s", "o"]) == 1
    assert stress_index_from_espeak("tʃantʃˈo", ["tʃ", "a", "n", "tʃ", "o"]) == 4
    assert stress_index_from_espeak("ˈaɣwa", ["a", "g", "w", "a"]) == 0
    # sin acento o núcleos que no cuadran → None
    assert stress_index_from_espeak("keso", ["k", "e", "s", "o"]) is None
    assert stress_index_from_espeak("kˈeso", ["k", "e", "s"]) is None


def test_default_stress_rules():
    assert default_stress_index(["k", "a", "s", "a"], "es") == 1  # llana
    assert default_stress_index(["p", "a", "p", "e", "l"], "es") == 3  # aguda (termina en l)
    assert default_stress_index(["ʃ", "a", "p", "o"], "fr") == 3
    assert default_stress_index(["t", "a", "b", "l", "ə"], "fr") == 1
    assert default_stress_index(["w", "ɔː", "t", "ɚ"], "en") == 1
    assert default_stress_index(["s", "t"], "es") is None


# ---------------------------------------------------------------- clases


def test_phone_class():
    assert phone_class("ˈa") == "vocal" and phone_class("ɔ̃") == "vocal"
    assert phone_class("p") == "oclusiva" and phone_class("ɡ") == "oclusiva"
    assert phone_class("tʃ") == "africada"
    assert phone_class("s") == "fricativa" and phone_class("ʝ") == "fricativa"
    assert phone_class("ɲ") == "nasal" and phone_class("ɾ") == "liquida"
    assert phone_class("sil") == "silencio"
    assert is_stop("k") and is_stop("dʒ") and not is_stop("s")


# ---------------------------------------------------------------- cortes


def _g(segs, lead, n):
    from utils.piper_synth import Grouped

    return Grouped(lead, segs, segs[-1][2], n)


def test_stop_includes_closure_and_burst_with_margin():
    # p ocupa 100–150 (cierre + explosión); no se corre a la explosión
    g = _g([("p", 100, 150), ("a", 150, 260)], 100, 400)
    cuts = plan_cuts(g, SR, margin_ms=20, min_dur_ms=0, include_silence=False)
    p = cuts[0]
    assert (p.core_start, p.core_end) == (100, 150)
    assert (p.start, p.end) == (80, 170)
    assert p.cls == "oclusiva" and p.pad_left == p.pad_right == 0


def test_margin_clipped_at_edges():
    g = _g([("a", 5, 100), ("s", 100, 195)], 5, 200)
    cuts = plan_cuts(g, SR, margin_ms=20, min_dur_ms=0, include_silence=False)
    assert (cuts[0].start, cuts[0].end) == (0, 120)
    assert (cuts[1].start, cuts[1].end) == (80, 200)


def test_min_duration_zero_padding():
    g = _g([("t", 100, 120), ("a", 120, 300)], 100, 400)
    cuts = plan_cuts(g, SR, margin_ms=10, min_dur_ms=80, pad_mode="ceros", include_silence=False)
    t = cuts[0]
    assert (t.start, t.end) == (90, 130)
    assert t.pad_left + t.pad_right == 40 and t.length == 80
    audio = np.ones(400, np.float32)
    seg = extract_cut(audio, t)
    assert len(seg) == 80 and seg[: t.pad_left].sum() == 0 and seg[-t.pad_right:].sum() == 0


def test_min_duration_context_padding_and_edge():
    g = _g([("t", 100, 120), ("a", 120, 300)], 100, 400)
    t = plan_cuts(g, SR, margin_ms=10, min_dur_ms=80, pad_mode="contexto", include_silence=False)[0]
    assert t.end - t.start == 80 and t.pad_left == t.pad_right == 0
    # cerca del borde: lo que no entra a la izquierda va a la derecha
    g2 = _g([("t", 5, 25), ("a", 25, 300)], 5, 400)
    t2 = plan_cuts(g2, SR, margin_ms=0, min_dur_ms=80, pad_mode="contexto", include_silence=False)[0]
    assert t2.start == 0 and t2.end == 80 and t2.length == 80


def test_silence_from_lead_and_trail():
    g = _g([("a", 300, 400)], 300, 1000)
    cuts = plan_cuts(g, SR, margin_ms=20, min_dur_ms=60, silence_max_ms=200)
    sil = [c for c in cuts if c.cls == "silencio"]
    assert [(c.index, c.start, c.end) for c in sil] == [(-1, 0, 200), (-2, 800, 1000)]
    # silencio inicial demasiado corto: no se corta
    g2 = _g([("a", 50, 400)], 50, 420)
    assert not [c for c in plan_cuts(g2, SR, margin_ms=20, min_dur_ms=60) if c.cls == "silencio"]


def test_bad_pad_mode():
    with pytest.raises(ValueError):
        plan_cuts(_g([("a", 0, 10)], 0, 10), SR, pad_mode="x")


# ---------------------------------------------------------------- variaciones


def test_variations_reproducible_and_in_range():
    d = {"noise_scale": 0.667, "noise_w_scale": 0.8}
    a = sample_variations(5, 42, "es|v|w1", d)
    b = sample_variations(5, 42, "es|v|w1", d)
    c = sample_variations(5, 42, "es|v|w2", d)
    e = sample_variations(5, 43, "es|v|w1", d)
    assert a == b and a != c and a != e
    assert [v.k for v in a] == list(range(5))
    for v in a:
        assert 0.667 * 0.75 <= v.noise_scale <= 0.667 * 1.25
        assert 0.8 * 0.75 <= v.noise_w_scale <= 0.8 * 1.25
        assert 0.85 <= v.length_scale <= 1.15
    # el prefijo no depende de cuántas se pidan
    assert sample_variations(2, 42, "es|v|w1", d) == a[:2]


# ---------------------------------------------------------------- calidad


def test_snr_clean_vs_noisy():
    rng = np.random.default_rng(0)
    t = np.arange(SR * 22) / 22050
    tone = 0.5 * np.sin(2 * np.pi * 200 * t[:22050])
    clean = np.concatenate([np.zeros(11025), tone, np.zeros(11025)]).astype(np.float32)
    noisy = clean + rng.normal(0, 0.05, clean.size).astype(np.float32)
    assert estimate_snr_db([clean], 22050) == 80.0  # tope
    assert 15 < estimate_snr_db([noisy], 22050) < 30


def test_merge_codepoint_durations():
    syms = [("^", 5), ("ˈ", 3), ("a", 10), ("ː", 4), ("t", 6), ("$", 5)]
    assert merge_codepoint_durations(syms) == [("aː", 17), ("t", 6)]


def test_quality_verdict_rejects_long_phonemes():
    sr = 1000
    good = [{"audio": np.r_[np.zeros(50), np.ones(300)].astype(np.float32),
             "symbols": [("^", 50), ("k", 80), ("a", 100), ("s", 90), ("$", 30)]}] * 5
    slow = [{"audio": np.r_[np.zeros(50), np.ones(1200)].astype(np.float32),
             "symbols": [("^", 50), ("k", 350), ("a", 450), ("s", 400), ("$", 30)]}] * 5
    mg, ms = quality_metrics(good, sr), quality_metrics(slow, sr)
    assert quality_verdict(mg)[0]
    ok, why = quality_verdict(ms)
    assert not ok and any("fonema" in w for w in why)


def test_gender_from_f0():
    assert gender_from_f0(210) == "F" and gender_from_f0(110) == "M"
    assert gender_from_f0(160) is None and gender_from_f0(float("nan")) is None


# ---------------------------------------------------------------- registro


def test_registry_filters(tmp_path):
    reg = {"voices": [
        {"voice_id": "a", "lang": "es", "model": "m1", "role": "train", "enabled": True},
        {"voice_id": "b", "lang": "es", "model": "m2", "speaker_id": 3, "role": "test", "enabled": True},
        {"voice_id": "c", "lang": "es", "model": "m3", "role": "train", "enabled": False},
        {"voice_id": "d", "lang": "fr", "model": "m4", "role": "train", "enabled": True},
    ]}
    assert [v.voice_id for v in voices_for("es", registry=reg)] == ["a", "b"]
    assert [v.voice_id for v in voices_for("es", role="test", registry=reg)] == ["b"]
    assert len(voices_for("es", registry=reg, enabled_only=False)) == 3
    assert voices_for("es", role="test", registry=reg)[0].slug == "m2_s3"
    assert VoiceEntry("x#1", "en", "en_US-libritts_r-medium", 1).slug == "en_US-libritts_r-medium_s1"


def test_is_quiet():
    from utils.piper_synth import is_quiet

    word = np.r_[np.zeros(100), 0.5 * np.ones(400)]
    assert is_quiet(np.full(100, 0.001), word)
    assert not is_quiet(np.full(100, 0.1), word)
