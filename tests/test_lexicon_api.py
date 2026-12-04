"""Diccionario, inventario de fonemas y audio de Piper en la API (api/lexicon.py), con un
léxico y un audio de juguete en tmp_path: no se toca data/."""
from __future__ import annotations

import json
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

INDEX_COLS = ["sample_id", "unit_id", "label", "voice", "speaker", "voice_id", "split", "voice_role", "params",
              "start_ms", "end_ms", "source_sample", "sr", "dur_ms", "file", "run_id"]


def _tsv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _wav(path, ms=100, sr=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * ms / 1000)) / sr
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16).tobytes())


def _p(**kw):
    # el índice guarda params como JSON con comillas dobles escapadas por csv
    return '"' + json.dumps(kw).replace('"', '""') + '"'


@pytest.fixture()
def lex(tmp_path, monkeypatch):
    from api import lexicon

    lx, au = tmp_path / "lexicon" / "fr", tmp_path / "audios" / "fr"
    _tsv(lx / "vocab.tsv", ["word_id", "word", "phonemes", "n_letters", "n_phonemes", "zipf", "split"], [
        {"word_id": "w_0001", "word": "chat", "phonemes": "ʃ a", "n_letters": 4, "n_phonemes": 2, "zipf": 5.1, "split": "train"},
        {"word_id": "w_0002", "word": "élève", "phonemes": "e l ɛ v", "n_letters": 5, "n_phonemes": 4, "zipf": 4.0, "split": "test"},
    ])
    _tsv(lx / "align.tsv", ["word_id", "word", "phonemes", "letter_targets", "alignment", "split"], [
        {"word_id": "w_0001", "word": "chat", "alignment": "c:ʃ|h:ε|a:a|t:ε", "split": "train"},
        {"word_id": "w_0002", "word": "élève", "alignment": "é:e|l:l|è:ɛ|v:v|e:ε", "split": "test"},
        {"word_id": "", "word": "chose", "alignment": "c:ʃ|h:ε|o:o|s:z|e:ε", "split": "pool"},
    ])
    _tsv(lx / "pseudowords.tsv", ["pseudo_id", "spelling", "phonemes", "n_letters", "n_phonemes", "rule_consistent", "spelling_source", "stress_source"], [
        {"pseudo_id": "p_001", "spelling": "chal", "phonemes": "ʃ a l", "n_letters": 4, "n_phonemes": 3, "rule_consistent": 1, "spelling_source": "x", "stress_source": "espeak"},
    ])
    (lx / "units.json").write_text(json.dumps({"voice": "fr", "phonemes": [
        {"id": "ph_00", "ipa": "ʃ", "n_pool_tokens": 2, "n_vocab_tokens": 1, "n_train_tokens": 1},
        {"id": "ph_01", "ipa": "a", "n_pool_tokens": 1, "n_vocab_tokens": 1, "n_train_tokens": 1},
    ]}), encoding="utf-8")
    words = []
    for v, role in (("fr_A", "train"), ("fr_B", "test")):
        for k in range(2):
            f = f"w_0001/{v}__v0{k}.wav"
            _wav(au / "words" / f, 200)
            words.append({"sample_id": f[:-4], "unit_id": "w_0001", "label": "chat", "voice": v, "voice_id": v, "split": "train",
                          "voice_role": role, "params": _p(length_scale=1.0 + k / 10, noise_scale=0.6), "sr": 16000, "dur_ms": 200,
                          "file": f, "run_id": "r"})
    _tsv(au / "words" / "index.tsv", INDEX_COLS, words)
    cuts = []
    for pos, (lab, a, b) in enumerate((("ʃ", 20, 90), ("a", 90, 170))):
        f = f"ph_0{pos}/w_0001__fr_A__v00__0{pos}.wav"
        _wav(au / "phonemes" / f, 70)
        cuts.append({"sample_id": f[:-4], "unit_id": f"ph_0{pos}", "label": lab, "voice": "fr_A", "voice_id": "fr_A", "split": "train",
                     "voice_role": "train", "params": _p(position=pos, core_start_ms=a, core_end_ms=b, **{"class": "vocal" if lab == "a" else "fricativa"}),
                     "start_ms": a - 20, "end_ms": b + 20, "source_sample": "w_0001/fr_A__v00", "sr": 16000, "dur_ms": b - a + 40, "file": f, "run_id": "r"})
    _tsv(au / "phonemes" / "index.tsv", INDEX_COLS, cuts)
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"voices": [
        {"voice_id": "fr_A", "lang": "fr", "speaker_name": "A", "gender": "F", "role": "train", "enabled": True},
        {"voice_id": "fr_B", "lang": "fr", "speaker_name": "B", "gender": "M", "role": "test", "enabled": True},
        {"voice_id": "fr_C", "lang": "fr", "speaker_name": "C", "role": "train", "enabled": False},
    ]}), encoding="utf-8")
    monkeypatch.setattr(lexicon, "LEXICON", tmp_path / "lexicon")
    monkeypatch.setattr(lexicon, "AUDIOS", tmp_path / "audios")
    monkeypatch.setattr(lexicon, "VOICE_REGISTRY", reg)
    lexicon._cache.clear()
    from api.main import app

    return TestClient(app)


def test_diccionario_busca_sin_tildes_y_por_ipa(lex):
    r = lex.get("/api/lexicon/fr", params={"q": "eleve"}).json()
    assert [w["spelling"] for w in r["rows"]] == ["élève"]
    assert r["rows"][0]["alignment"][0] == ["é", "e"]
    assert [w["id"] for w in lex.get("/api/lexicon/fr", params={"q": "ʃa"}).json()["rows"]] == ["w_0001"]
    r = lex.get("/api/lexicon/fr", params={"phoneme": "ɛ"}).json()
    assert r["total"] == 1 and r["rows"][0]["n_audio"] == 0
    assert r["splits"] == {"train": 1, "test": 1}
    assert [v["voice_id"] for v in r["voices"]] == ["fr_A", "fr_B"]  # fr_C deshabilitada


def test_entrada_agrupa_por_voz_y_trae_los_cortes(lex):
    e = lex.get("/api/lexicon/fr/entry/w_0001").json()
    assert {g["voice_id"]: len(g["samples"]) for g in e["samples"]} == {"fr_A": 2, "fr_B": 2}
    assert e["samples"][0]["samples"][1]["params"]["length_scale"] == 1.1
    assert [c["label"] for c in e["cuts"]["w_0001/fr_A__v00"]] == ["ʃ", "a"]
    assert lex.get("/api/lexicon/fr/entry/w_9999").status_code == 404
    p = lex.get("/api/lexicon/fr/entry/p_001", params={"kind": "pseudowords"}).json()
    assert p["entry"]["rule_consistent"] is True and p["cuts"] == {}


def test_inventario_cuenta_grafemas_y_cortes(lex):
    inv = lex.get("/api/phonemes/fr").json()
    sh = next(p for p in inv["phonemes"] if p["ipa"] == "ʃ")
    # c:ʃ + h muda → grafema «ch» (sólo el vocabulario: «chose» es del pool)
    assert sh["spellings"] == [{"letters": "ch", "n": 1, "p": 1.0}]
    assert sh["examples"][0]["grapheme"] == "ch"
    assert (sh["n_cuts"], sh["n_cuts_train_voices"], sh["class"]) == (1, 1, "fricativa")
    s = lex.get("/api/phonemes/fr/samples", params={"label": "ʃ"}).json()
    assert s["total"] == 1 and s["by_voice"][0]["samples"][0]["word"] == "chat"


def test_audio_sirve_wav_y_no_sale_de_su_carpeta(lex):
    r = lex.get("/api/audio/piper", params={"lang": "fr", "kind": "words", "file": "w_0001/fr_A__v00.wav"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    for bad in ("../phonemes/index.tsv", "../../lexicon/fr/vocab.tsv", "w_0001/no_existe.wav"):
        assert lex.get("/api/audio/piper", params={"lang": "fr", "kind": "words", "file": bad}).status_code == 404
    assert lex.get("/api/audio/piper", params={"lang": "xx", "kind": "words", "file": "a.wav"}).status_code == 404


def test_cortes_dibujados_sobre_la_palabra(lex):
    from api import lexicon

    assert lexicon.word_marks("fr", "words", "w_0001/fr_A__v00.wav") == [(20, 90, "ʃ"), (90, 170, "a")]
    assert lexicon.word_marks("fr", "words", "w_0001/fr_B__v00.wav") == []
    r = lex.get("/api/audio/piper/preview", params={"lang": "fr", "kind": "words", "file": "w_0001/fr_A__v00.wav", "marks": "true"})
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_documentos_de_tesis_y_fonemas(lex):
    for doc, key in (("tesis", "predicciones"), ("fonemas", "sesgo")):
        d = lex.get(f"/api/docs/{doc}").json()
        assert d["title"] and key in [s["key"] for s in d["sections"]]
    assert lex.get("/api/docs/no_existe").status_code == 404


def test_palabras_del_pool_y_sus_cortes_van_aparte(lex, tmp_path):
    from api import lexicon

    lx, au = tmp_path / "lexicon" / "fr", tmp_path / "audios" / "fr"
    _tsv(lx / "pool_extra.tsv", ["word_id", "word", "phonemes", "n_letters", "n_phonemes", "zipf", "split", "targets"], [
        {"word_id": "x_0001", "word": "chose", "phonemes": "ʃ o z", "n_letters": 5, "n_phonemes": 3, "zipf": 5.5, "split": "pool_extra", "targets": "ʃ"},
    ])
    f = "x_0001/fr_A__v00.wav"
    _wav(au / "pool_words" / f, 200)
    _tsv(au / "pool_words" / "index.tsv", INDEX_COLS, [{"sample_id": f[:-4], "unit_id": "x_0001", "label": "chose", "voice_id": "fr_A",
                                                         "split": "pool_extra", "voice_role": "train", "params": _p(), "dur_ms": 200, "file": f}])
    c = "ph_00/x_0001__fr_A__v00__00.wav"
    _wav(au / "phonemes_pool" / c, 70)
    _tsv(au / "phonemes_pool" / "index.tsv", INDEX_COLS, [{"sample_id": c[:-4], "unit_id": "ph_00", "label": "ʃ", "voice_id": "fr_A",
                                                            "split": "pool_extra", "voice_role": "train", "dur_ms": 70, "file": c,
                                                            "source_sample": "x_0001/fr_A__v00",
                                                            "params": _p(position=0, core_start_ms=10, core_end_ms=60, **{"class": "fricativa"})}])
    (lx / "pool_extra.json").write_text(json.dumps({"min_tokens": 20, "agregados": {"ʃ": 1}, "n_words": 1, "no_llegan": ["ʃ"]}))
    lexicon._cache.clear()
    r = lex.get("/api/lexicon/fr", params={"kind": "pool"}).json()
    assert [w["targets"] for w in r["rows"]] == [["ʃ"]] and r["rows"][0]["n_audio"] == 1
    e = lex.get("/api/lexicon/fr/entry/x_0001", params={"kind": "pool"}).json()
    assert e["samples"][0]["samples"][0]["kind"] == "pool_words"
    assert [c["kind"] for c in e["cuts"]["x_0001/fr_A__v00"]] == ["phonemes_pool"]
    sh = next(p for p in lex.get("/api/phonemes/fr").json()["phonemes"] if p["ipa"] == "ʃ")
    assert (sh["n_cuts"], sh["n_cuts_pool"], sh["n_pool_extra_tokens"]) == (1, 1, 1)
    s = lex.get("/api/phonemes/fr/samples", params={"label": "ʃ"}).json()
    assert s["total"] == 2 and s["total_pool"] == 1
    assert [(x["word"], x["pool"]) for x in s["by_voice"][0]["samples"]] == [("chat", False), ("chose", True)]
    assert lexicon.word_marks("fr", "pool_words", f) == [(10, 60, "ʃ")]
    assert lex.get("/api/audio/piper", params={"lang": "fr", "kind": "phonemes_pool", "file": c}).status_code == 200
    # el vocabulario no cambia: la palabra del pool no aparece entre las palabras
    assert "chose" not in [w["spelling"] for w in lex.get("/api/lexicon/fr").json()["rows"]]


# ---------------------------------------------------------------------------
# MSWC: palabras (clips enteros) y fonemas (tramos de un clip, recortados como al entrenar)
# ---------------------------------------------------------------------------


@pytest.fixture()
def mswc(lex, tmp_path):
    from api import audio_index

    au = tmp_path / "audios" / "fr"
    words, cuts = [], []
    for i, (spk, role) in enumerate((("aa11", "train"), ("bb22", "test"), ("cc33", "val"))):
        f = f"w_0001/mswc_{i}.wav"
        _wav(au / "mswc_words" / f, 400)
        words.append({"sample_id": f[:-4], "unit_id": "w_0001", "label": "chat", "voice": "mswc", "speaker": spk,
                      "voice_id": f"mswc:{spk}", "split": role, "voice_role": role, "params": _p(gender="MALE"),
                      "sr": 16000, "dur_ms": 400, "file": f, "run_id": "r"})
        for pos, (lab, a, b) in enumerate((("ʃ", 60, 160), ("a", 200, 220))):
            cuts.append({"sample_id": f"ph_0{pos}/w_0001__mswc_{i}__0{pos}", "unit_id": f"ph_0{pos}", "label": lab, "voice": "mswc",
                         "speaker": spk, "voice_id": f"mswc:{spk}", "split": role, "voice_role": role,
                         "params": _p(per=0.2, pos=pos, word_id="w_0001"), "start_ms": f"{a:.2f}", "end_ms": f"{b:.2f}",
                         "source_sample": f"w_0001/mswc_{i}", "sr": 16000, "dur_ms": b - a, "file": f"../mswc_words/{f}", "run_id": "r"})
    _tsv(au / "mswc_words" / "index.tsv", INDEX_COLS, words)
    cuts.sort(key=lambda r: r["unit_id"])  # el índice real está agrupado por unidad
    _tsv(au / "mswc_phonemes" / "index.tsv", INDEX_COLS, cuts)
    audio_index._cache.clear()
    return lex


def test_tipos_de_audio_incluyen_mswc():
    from api import audio_index, lexicon

    assert {"mswc_words", "mswc_phonemes"} <= set(lexicon.KINDS)
    assert lexicon.KINDS == audio_index.KINDS


def test_mswc_resumen_por_rol_y_hablantes(mswc):
    s = mswc.get("/api/audio/summary", params={"lang": "fr", "kind": "mswc_words"}).json()
    assert s["rows"] == 3 and s["roles"] == {"train": 1, "test": 1, "val": 1}
    assert s["speakers"] == {"train": 1, "test": 1, "val": 1} and s["voices"] == []
    p = mswc.get("/api/audio/summary", params={"lang": "fr", "kind": "mswc_phonemes"}).json()
    assert [u["label"] for u in p["units"]] == ["ʃ", "a"] and p["sliced"] is True
    w = mswc.get("/api/audio/summary", params={"lang": "fr", "kind": "words"}).json()
    assert {v["voice_id"]: v["roles"] for v in w["voices"]} == {"fr_A": {"train": 2}, "fr_B": {"test": 2}}
    assert mswc.get("/api/audio/summary", params={"lang": "xx", "kind": "words"}).status_code == 422


def test_mswc_filtra_por_rol_y_unidad(mswc):
    b = mswc.get("/api/audio/browse", params={"lang": "fr", "kind": "mswc_phonemes", "unit": "ph_01", "role": "test"}).json()
    assert [s["sample_id"] for s in b["samples"]] == ["ph_01/w_0001__mswc_1__01"]
    b = mswc.get("/api/audio/browse", params={"lang": "fr", "kind": "mswc_words", "per_unit": 2}).json()
    assert len(b["samples"]) == 2  # a lo sumo 2 por palabra
    b = mswc.get("/api/audio/browse", params={"lang": "fr", "kind": "words", "voice": "fr_B"}).json()
    assert {s["voice_id"] for s in b["samples"]} == {"fr_B"}


def test_corte_de_mswc_se_recorta_con_margen_y_minimo(mswc):
    import io

    import soundfile as sf

    from api import audio_index

    # 60–160 ms ± 20 ms de margen = 140 ms del clip de 400 ms
    r = mswc.get("/api/audio/sample", params={"lang": "fr", "kind": "mswc_phonemes", "sample_id": "ph_00/w_0001__mswc_0__00"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    y, sr = sf.read(io.BytesIO(r.content))
    assert abs(len(y) / sr * 1000 - 140) < 1
    # 200–220 ms: 60 ms con margen, justo el mínimo; con 210–220 sería 50 ms y se rellena hasta 60
    _, row, marks = audio_index.wav_bytes("fr", "mswc_phonemes", "ph_01/w_0001__mswc_0__01")
    assert marks == [(20.0, 40.0, "a")]
    import numpy as np

    from training.piper_dataset import slice_cut

    seg = slice_cut(np.zeros(16000, dtype=np.float32), 16000, 210, 220)
    assert len(seg) == 960  # 60 ms a 16 kHz
    # el clip entero se pide como palabra; el corte, nunca como archivo
    assert mswc.get("/api/audio/sample", params={"lang": "fr", "kind": "mswc_words", "sample_id": "w_0001/mswc_0"}).status_code == 200
    assert mswc.get("/api/audio/piper", params={"lang": "fr", "kind": "mswc_phonemes", "file": "../mswc_words/w_0001/mswc_0.wav"}).status_code == 404
    assert mswc.get("/api/audio/sample", params={"lang": "fr", "kind": "mswc_phonemes", "sample_id": "ph_00/nada"}).status_code == 404
    pv = mswc.get("/api/audio/sample/preview", params={"lang": "fr", "kind": "mswc_phonemes", "sample_id": "ph_00/w_0001__mswc_0__00"})
    assert pv.status_code == 200 and pv.content[:4] == b"\x89PNG"


def test_muestra_no_sale_de_data_audios(mswc, tmp_path):
    from api import audio_index

    au = tmp_path / "audios" / "fr"
    _tsv(au / "mswc_words" / "index.tsv", INDEX_COLS, [{"sample_id": "w_0001/x", "unit_id": "w_0001", "label": "x", "voice_id": "mswc:z",
                                                        "voice_role": "train", "split": "train", "params": _p(), "dur_ms": 1,
                                                        "file": "../../../lexicon/fr/vocab.tsv"}])
    audio_index._cache.clear()
    assert mswc.get("/api/audio/sample", params={"lang": "fr", "kind": "mswc_words", "sample_id": "w_0001/x"}).status_code == 404


def test_reglas_por_letra(lex, tmp_path):
    from api import lexicon

    (tmp_path / "lexicon" / "fr" / "letter_rules.json").write_text(json.dumps({
        "created": "x", "script": "scripts/build_letter_rules.py", "commit": "abc", "dirty": False, "params": {"eps_threshold": 0.5},
        "rules": {"h": {"phonemes": [], "p": 0.0, "p_silence": 0.9, "n": 10, "counts": {"ε": 9}, "source": "train"},
                  "a": {"phonemes": ["a"], "p": 1.0, "p_silence": 0.0, "n": 5, "counts": {"a": 5}, "source": "train"}},
        "letters_without_rule": [], "summary": {"test": {"n_words": 1, "mean_repair_distance": 1.0}},
        "words": [{"word_id": "w_0001", "word": "chat", "split": "train", "phonemes": ["ʃ", "a"], "rule_reading": ["k", "a", "t"], "repair_distance": 2},
                  {"word_id": "w_0002", "word": "élève", "split": "test", "phonemes": ["e", "l", "ɛ", "v"], "rule_reading": ["e", "l", "ɛ", "v"], "repair_distance": 0}]}),
        encoding="utf-8")
    lexicon._cache.clear()
    r = lex.get("/api/rules/fr").json()
    assert [l["letter"] for l in r["letters"]] == ["a", "h"] and r["meta"]["commit"] == "abc"
    assert lex.get("/api/rules/fr", params={"only_repair": "true"}).json()["total"] == 1
    assert lex.get("/api/rules/fr", params={"split": "test"}).json()["words"][0]["word"] == "élève"
    assert lex.get("/api/rules/es").json()["exists"] is False
