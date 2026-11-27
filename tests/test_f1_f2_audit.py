"""Correcciones de la auditoría de F1/F2: formas únicas, acento de espeak, procedencia, calidad
de voces y pre-registro. Sin web ni GPU (espeak-ng por ctypes; se saltean si no está)."""
import csv
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from utils import ipa
from utils.piper_synth import VoiceEntry, plan_stress, to_piper_text
from utils.provenance import git_info, sha256_file
from utils.vocab_builder import FormFilter, is_roman_ivx, shared_forms, strip_diacritics

ROOT = Path(__file__).resolve().parents[1]
try:
    ipa.espeak_version()
    HAS_ESPEAK = True
except OSError:
    HAS_ESPEAK = False
needs_espeak = pytest.mark.skipif(not HAS_ESPEAK, reason="libespeak-ng.so.1 no está")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 1. formas únicas


def test_form_filter_keeps_most_frequent():
    f = FormFilter("es")
    for w, ph in (("hay", "a i"), ("llamó", "ʝ a m o"), ("vos", "b o s")):
        assert f.check(w, ph.split()) is None
        f.accept(w, ph.split())
    assert f.check("ahí", "a i".split()) == "homofono:hay"
    assert f.check("llamo", "ʝ a m o".split()) == "variante_tilde:llamó"
    assert f.check("voz", "b o s".split()) == "homofono:vos"
    assert f.check("ii", ["d", "o", "s"]) == "numero_romano"
    assert f.check("vi", ["b", "i"]) is None  # 'vi' es palabra en español
    assert f.check("ok", ["o", "k"]) == "sigla"
    assert f.check("manuel", ["m", "a", "n", "w", "e", "l"]) == "nombre_propio"
    assert FormFilter("en").check("robert", ["ɹ", "ɑ", "b", "ɚ", "t"]) == "nombre_propio"
    assert is_roman_ivx("xiv") and not is_roman_ivx("vix") and not is_roman_ivx("i")
    assert strip_diacritics("llamó") == "llamo"


def test_form_filter_letter_by_letter_acronyms():
    names = {"u": ["j", "u"], "k": ["k", "eɪ"], "a": ["a"], "y": ["i"]}
    f = FormFilter("en", letter_reading=lambda ch: names[ch])
    assert f.check("uk", ["j", "u", "k", "eɪ"]) == "sigla"
    # a + y → a i no es sigla: ninguna letra leída por su nombre
    assert FormFilter("es", letter_reading=lambda ch: names[ch]).check("ay", ["a", "i"]) is None


@pytest.mark.parametrize("lang", ["es", "fr", "en"])
def test_vocab_has_no_shared_forms(lang):
    path = ROOT / "data/lexicon" / lang / "vocab.tsv"
    if not path.exists():
        pytest.skip("F1 no generado")
    rows = list(csv.DictReader(open(path, encoding="utf8"), delimiter="\t"))
    ipas = [r["phonemes"] for r in rows]
    assert len(ipas) == len(set(ipas)), "IPA repetida dentro del vocabulario"
    bare = [strip_diacritics(r["word"]) for r in rows]
    assert len(bare) == len(set(bare)), "grafías que difieren sólo en tildes"
    train_ipa = {r["phonemes"] for r in rows if r["split"] == "train"}
    assert not [r["word"] for r in rows if r["split"] == "test" and r["phonemes"] in train_ipa]


def test_shared_forms_helper():
    class E:
        def __init__(self, w, ph):
            self.word, self.phonemes = w, ph.split()
    out = shared_forms([E("más", "m a s"), E("casa", "k a s a")], [E("mas", "m a s"), E("perro", "p e r o")])
    assert out["bare_spelling"] == ["mas"] and out["ipa"] == ["m a s"] and out["spelling"] == []


# ---------------------------------------------------------------- 2/8. acento


def test_stress_from_raw_handles_normalization():
    # ᵻ, ɚ y l silábica cambian el número de unidades: se cuenta sobre las normalizadas
    st = ipa.stress_from_raw("ɹ_ᵻ_m_ˈɛ_m_b_ɚ", "en", "remember")
    assert (st.index, st.kind) == (3, "primary")
    st = ipa.stress_from_raw("ˌɪ_n_d_ᵻ_v_ˈɪ_dʒ_uː_əl", "en", "individual")
    assert st.index == 5
    assert ipa.stress_from_raw("ˈaɪ", "es", "hay").index == 0  # diptongo partido a i
    assert ipa.stress_from_raw("m_i_j_j_ˈo_n_e_s", "es", "millones").index == 3  # jj → ʝ cruza el corte
    assert ipa.stress_from_raw("h_ˌæ_d", "en", "had").mark == "ˌ"
    assert ipa.stress_from_raw("ʌ_v", "en", "of").kind == "none"
    assert ipa.stress_from_raw("k_ˈa_s_a", "es", "casa", phonemes=["k", "a", "s"]).kind == "mismatch"


def test_to_piper_text_secondary_mark():
    assert to_piper_text(["h", "æ", "d"], 1, "ˌ") == "[[hˌæd]]"
    with pytest.raises(ValueError):
        to_piper_text(["a"], 0, "x")


@needs_espeak
def test_plan_stress_sources():
    p = plan_stress(["ɹ", "ɪ", "m", "ɛ", "m", "b", "ɚ"], "en", "espeak", "remember")
    assert (p.index, p.source) == (3, "espeak")
    p = plan_stress(["ʌ", "v"], "en", "espeak", "of")
    assert p.index is None and p.source == "espeak" and p.detail == "sin_acento"
    # grafía que espeak no lee como los fonemas pedidos → regla
    p = plan_stress(["k", "a", "s", "a"], "es", "espeak", "perro")
    assert p.source == "regla" and p.index == 1
    assert plan_stress(["k", "a", "s", "a"], "es", "espeak", None).source == "regla"
    assert plan_stress(["k", "a"], "es", "none").source == "none"


@needs_espeak
@pytest.mark.parametrize("lang", ["es", "fr", "en"])
def test_vocab_stress_from_espeak_at_least_95pct(lang):
    path = ROOT / "data/lexicon" / lang / "vocab.tsv"
    units = ROOT / "data/lexicon" / lang / "units.json"
    if not path.exists():
        pytest.skip("F1 no generado")
    voice = json.loads(units.read_text())["voice"] if units.exists() else None
    rows = list(csv.DictReader(open(path, encoding="utf8"), delimiter="\t"))
    src = [plan_stress(r["phonemes"].split(), lang, "espeak", r["word"], voice).source for r in rows]
    assert src.count("espeak") / len(src) >= 0.95


# ---------------------------------------------------------------- 3. procedencia


def test_git_info_sees_untracked(tmp_path):
    def g(*a):
        subprocess.check_call(["git", *a], cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    g("init", "-q")
    (tmp_path / "a.txt").write_text("1")
    g("add", "a.txt")
    g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")
    assert git_info(tmp_path)["dirty"] is False
    (tmp_path / "nuevo.txt").write_text("sin seguimiento")
    info = git_info(tmp_path)
    assert info["dirty"] is True and info["untracked"] == ["nuevo.txt"]
    (tmp_path / "nuevo.txt").unlink()
    (tmp_path / "a.txt").write_text("2")
    g("add", "a.txt")  # preparado: git diff --quiet no lo veía
    info = git_info(tmp_path)
    assert info["dirty"] is True and "a.txt" in info["diff_stat"]


def test_sha256_cache(tmp_path):
    f = tmp_path / "v.onnx"
    f.write_bytes(b"abc")
    cache = tmp_path / "cache.json"
    h = sha256_file(f, cache)
    assert h == sha256_file(f) and json.loads(cache.read_text())[str(f.resolve())]["sha256"] == h
    f.write_bytes(b"abcd")  # cambia tamaño → se recalcula
    assert sha256_file(f, cache) == sha256_file(f) != h


def test_voice_without_quality_does_not_pass():
    gen = _load_script("generate_audio_piper")
    vs = [VoiceEntry("a", "es", "a"), VoiceEntry("b", "es", "b")]
    q = {"voces": [{"voice_id": "a", "pass": True, "reasons": []}]}
    with pytest.raises(gen.QualityMissing):
        gen.filter_by_quality(vs, q)
    with pytest.raises(gen.QualityMissing):
        gen.filter_by_quality(vs, None)  # sin quality.json tampoco pasa sin filtro
    keep, rej, ev = gen.filter_by_quality(vs, q, evaluate=lambda v: {"voice_id": v.voice_id, "pass": False,
                                                                     "reasons": ["SNR"]})
    assert [v.voice_id for v in keep] == ["a"] and rej == [{"voice_id": "b", "reasons": ["SNR"]}] and len(ev) == 1


def test_alignment_check_pins_revision():
    from utils import alignment_check as AC
    assert len(AC.MODEL_REVISION) == 40
    out = AC.run_check([], aligner=lambda a, sr, p: None)
    assert "aligner_revision" in out


# ---------------------------------------------------------------- 5. pre-registro


def test_preregistro_decision():
    bl = _load_script("build_lexicon")
    head = "Generado por `scripts/build_lexicon.py` el {}, commit x.\n"
    old = "# P\n" + head.format("ayer") + "cuerpo A\n"
    assert bl.preregistro_decision(old, None, False) == "write"
    assert bl.preregistro_decision("# P\n" + head.format("hoy") + "cuerpo A\n", old, False) == "unchanged"
    new = "# P\n" + head.format("hoy") + "cuerpo B\n"
    assert bl.preregistro_decision(new, old, False) == "refuse"
    assert bl.preregistro_decision(new, old, True) == "write"


def test_opacity_ci_definition_matches_code():
    p = ROOT / "experiments/opacity/opacity.json"
    if not p.exists():
        pytest.skip("F1 no generado")
    o = json.loads(p.read_text())
    assert "percentil desplazado" in o["definitions"]["ci"]
    assert o["provenance"]["inputs"]["wikipron_source"]["commit"]
    assert "percentil desplazado" in (ROOT / "PREREGISTRO.md").read_text()


def test_select_vocab_match_on_deja_letras_como_covariable():
    """Con match_on = (n_fonemas, Zipf) un idioma con dígrafos conserva sus letras de más;
    igualando también las letras, la selección se las saca."""
    from types import SimpleNamespace as NS

    import numpy as np

    from utils.vocab_builder import select_vocab

    rng = np.random.default_rng(0)

    def pool(extra_letters_p, n=400):
        out = []
        for i in range(n):
            nph = int(rng.integers(3, 8))
            extra = int(rng.random() < extra_letters_p) * int(rng.integers(1, 3))
            out.append(NS(word=f"w{i}", n_phonemes=nph, n_letters=nph + extra, zipf=float(rng.uniform(3, 6)), phonemes=["a"] * nph))
        return out

    pools = {"a": pool(0.05), "b": pool(0.8)}
    gap = lambda rows: np.mean([e.n_letters - e.n_phonemes for e in rows])
    sel, rep = select_vocab(pools, n=60, seed=0, match_on=("n_phonemes", "zipf"))
    assert rep["covariates"] == ["n_letters"] and rep["smd_ok"]
    assert gap(sel["b"]) - gap(sel["a"]) > 0.8
    sel3, _ = select_vocab(pools, n=60, seed=0)
    assert gap(sel3["b"]) - gap(sel3["a"]) < gap(sel["b"]) - gap(sel["a"])


def test_select_pool_extra_completa_las_clases_chicas():
    from utils.vocab_builder import select_pool_extra

    vocab = [{"word": "aa", "phonemes": "a a", "split": "train"}, {"word": "ab", "phonemes": "a b", "split": "train"},
             {"word": "ac", "phonemes": "a c", "split": "test"}]
    pool = [
        {"word": "ab", "phonemes": "a b", "zipf": "9", "status": "ok", "in_vocab": "1"},   # está en el vocabulario
        {"word": "bb", "phonemes": "b b", "zipf": "6", "status": "ok", "in_vocab": "0"},
        {"word": "ba", "phonemes": "b a", "zipf": "5", "status": "ok", "in_vocab": "0"},
        {"word": "bc", "phonemes": "b c", "zipf": "4", "status": "homofono", "in_vocab": "0"},  # descartada en F1
        {"word": "cc", "phonemes": "c c", "zipf": "3", "status": "ok", "in_vocab": "0"},
        {"word": "xa", "phonemes": "a c", "zipf": "8", "status": "ok", "in_vocab": "0"},  # misma IPA que «ac»
    ]
    r = select_pool_extra(vocab, pool, min_tokens=3)
    # a tiene 3 en train; b tiene 1 y necesita 2; c (sólo en test) tiene 0 y necesita 3
    assert r["before"] == {"b": 1, "c": 0}
    assert [w["word"] for w, _ in r["words"]] == ["bb", "cc"]
    assert r["after"] == {"b": 3, "c": 2} and r["short"] == ["c"]
    assert r["words"][0][1] == ["b"]
