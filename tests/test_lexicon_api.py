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


def test_gtts_no_borra_el_audio_de_piper(tmp_path, monkeypatch):
    from api import jobs

    idx = tmp_path / "audios" / "es" / "words" / "index.tsv"
    idx.parent.mkdir(parents=True)
    idx.write_text("x\n")
    monkeypatch.setattr(jobs, "DATA", tmp_path)

    class Ctx:
        params = {"pitch": [1, 1], "speed": [1, 1], "volume": [1, 1], "num_variaciones": 1}

    with pytest.raises(RuntimeError, match="Piper"):
        jobs.generate_audio(Ctx())
    assert idx.exists()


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
