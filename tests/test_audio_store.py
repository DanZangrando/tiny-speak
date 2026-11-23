"""Tests de utils/audio_store.py y de utils/alignment_check.py (con un alineador doble)."""
import json

import numpy as np
import pytest

from utils import audio_store as A
from utils.alignment_check import boundary_errors, run_check, summarize, to_tokens


def test_layout_index_and_filters(tmp_path):
    sr = 16000
    with A.AudioStore(tmp_path, "es", "words") as st:
        st.add("es_0001", "vozA__v00", np.zeros(1600), sr, label="casa", voice="vozA", split="train",
               voice_role="train", params={"length_scale": 1.0})
        st.add("es_0001", "vozB__v00", np.zeros(800), sr, label="casa", voice="vozB", split="train",
               voice_role="test")
        st.add("es_0002", "vozA__v00", np.zeros(800), sr, label="queso", voice="vozA", split="test",
               voice_role="train")
    assert (tmp_path / "es" / "words" / "es_0001" / "vozA__v00.wav").exists()
    rows = A.read_index(tmp_path, "es", "words")
    assert [r["sample_id"] for r in rows] == ["es_0001/vozA__v00", "es_0001/vozB__v00", "es_0002/vozA__v00"]
    assert list(rows[0].keys()) == A.COLUMNS
    assert rows[0]["dur_ms"] == "100.00" and json.loads(rows[0]["params"]) == {"length_scale": 1.0}
    assert len(A.list_samples(tmp_path, "es", "words", split="train")) == 2
    assert len(A.list_samples(tmp_path, "es", "words", voice="vozB")) == 1
    assert len(A.list_samples(tmp_path, "es", "words", voice_role="train")) == 2
    assert A.units(tmp_path, "es", "words") == ["es_0001", "es_0002"]
    # los idiomas quedan separados
    assert A.read_index(tmp_path, "fr", "words") == []


def test_reopen_appends_and_replaces(tmp_path):
    with A.AudioStore(tmp_path, "fr", "phonemes") as st:
        st.add("ph_0061", "w1__v00__01", np.zeros(10), 1000, start_ms=12.5, end_ms=80.0, source_sample="fr_1/v")
    with A.AudioStore(tmp_path, "fr", "phonemes") as st:
        st.add("ph_0061", "w1__v00__01", np.zeros(20), 1000)  # reemplaza
        st.add("sil", "w1__v00__ini", np.zeros(20), 1000)
    rows = A.read_index(tmp_path, "fr", "phonemes")
    assert len(rows) == 2 and rows[0]["dur_ms"] == "20.00"
    A.clear(tmp_path, "fr", "phonemes")
    assert not (tmp_path / "fr" / "phonemes").exists()


def test_clear_only_touches_kind(tmp_path):
    with A.AudioStore(tmp_path, "es", "words") as st:
        st.add("w", "s", np.zeros(10), 1000)
    with A.AudioStore(tmp_path, "es", "phonemes") as st:
        st.add("p", "s", np.zeros(10), 1000)
    A.clear(tmp_path, "es", "words")
    assert (tmp_path / "es" / "phonemes" / "index.tsv").exists()


def test_ids_and_validation(tmp_path):
    assert A.phoneme_unit_id("tʃ") == "ph_0074-0283"
    assert A.phoneme_unit_id("sil") == "sil"
    assert A.phoneme_unit_id("a", {"a": "es_a"}) == "es_a"
    st = A.AudioStore(tmp_path, "en", "words")
    with pytest.raises(ValueError):
        st.add("casa ñ", "s", np.zeros(10), 1000)
    with pytest.raises(ValueError):
        A.kind_dir(tmp_path, "de", "words")
    with pytest.raises(ValueError):
        A.kind_dir(tmp_path, "es", "letters")


def test_provenance(tmp_path):
    st = A.AudioStore(tmp_path, "es", "pseudowords")
    st.add("pa_1", "v", np.zeros(10), 1000)
    p = st.write_provenance({"seed": 3})
    d = json.loads(p.read_text())
    assert d["lang"] == "es" and d["kind"] == "pseudowords" and d["n_samples"] == 1 and d["seed"] == 3


def test_provenance_per_run_and_voice_id(tmp_path):
    with A.AudioStore(tmp_path, "fr", "words", run_id="r1") as st:
        st.add("w_0001", "a", np.zeros(10), 1000, voice="fr_FR-upmc-medium", speaker=0)
        st.add("w_0002", "a", np.zeros(10), 1000, voice="es_AR-daniela-high")
    st.write_provenance({"seed": 1, "created": "t1"})
    with A.AudioStore(tmp_path, "fr", "words", run_id="r2") as st2:
        st2.add("w_0002", "a", np.zeros(10), 1000, voice="x", voice_id="x#9")
    st2.write_provenance({"seed": 2, "created": "t2"})
    d = tmp_path / "fr" / "words"
    # la procedencia de la primera corrida no se pisa
    assert json.loads((d / "provenance_r1.json").read_text())["seed"] == 1
    assert json.loads((d / "provenance_r2.json").read_text())["seed"] == 2
    assert [r["run_id"] for r in A.read_runs(tmp_path, "fr", "words")] == ["r1", "r2"]
    rows = {r["unit_id"]: r for r in A.read_index(tmp_path, "fr", "words")}
    assert rows["w_0001"]["run_id"] == "r1" and rows["w_0002"]["run_id"] == "r2"
    assert rows["w_0001"]["voice_id"] == "fr_FR-upmc-medium#0"
    assert rows["w_0002"]["voice_id"] == "x#9"
    assert A.voice_id_of("es_AR-daniela-high") == "es_AR-daniela-high"


# ---------------------------------------------------------------- alineación


def test_to_tokens_greedy():
    vocab = {"t": 1, "ʃ": 2, "tʃ": 3, "a": 4}
    assert to_tokens("tʃ", vocab) == [3]
    assert to_tokens("ˈa", vocab) == [4]
    assert to_tokens("x", vocab) is None


def test_boundary_errors_with_fake_aligner():
    # el doble devuelve los inicios corridos +30 ms en oclusivas y 0 en el resto
    def fake(audio, sr, phonemes):
        if "x" in phonemes:
            return None
        starts, t = [], 0.0
        for p in phonemes:
            starts.append(t + (0.03 if p in ("p", "t") else 0.0))
            t += 0.1
        return starts

    items = [
        {"voice": "v1", "unit_id": "w1", "phonemes": ["s", "a", "p", "a"], "starts_ms": [0, 100, 200, 300],
         "audio": np.zeros(10), "sr": 1000},
        {"voice": "v2", "unit_id": "w2", "phonemes": ["x", "a"], "starts_ms": [0, 100],
         "audio": np.zeros(10), "sr": 1000},
    ]
    rows, skipped = boundary_errors(items, fake)
    assert len(rows) == 3  # sin el primer límite
    assert [round(r["error_ms"], 6) for r in rows] == [0.0, -30.0, 0.0]
    assert skipped == [{"voice": "v2", "unit_id": "w2", "phonemes": ["x", "a"]}]
    s = summarize(rows)
    assert s["total"]["n"] == 3 and s["por_clase"]["oclusiva"]["sesgo_ms"] == -30.0
    assert s["sin_oclusivas"]["error_abs_mediano_ms"] == 0.0
    out = run_check(items, aligner=fake)
    assert out["n_skipped"] == 1 and out["summary"]["por_voz"]["v1"]["dentro_20ms"] == pytest.approx(2 / 3, abs=1e-3)


def test_units_map_formats(tmp_path):
    import importlib.util, sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parents[1] / "scripts" / "generate_audio_piper.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    p = tmp_path / "units.json"
    p.write_text(json.dumps({"phonemes": [{"id": "ph_00", "ipa": "a"}, {"id": "ph_01", "ipa": "tʃ"}]}))
    assert gen.load_units_map("es", str(p)) == {"a": "ph_00", "tʃ": "ph_01"}
    p.write_text(json.dumps({"phonemes": {"a": "x"}}))
    assert gen.load_units_map("es", str(p)) == {"a": "x"}
