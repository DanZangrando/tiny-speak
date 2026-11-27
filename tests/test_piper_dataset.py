"""Datos de los jueces desde el audio de Piper (training/piper_dataset.py) y el informe de test
(training/runner.judge_report), con un índice de juguete en tmp_path: sin GPU ni data/."""
from __future__ import annotations

import json
import wave

import numpy as np
import pytest
import torch

from training.piper_dataset import LengthBatchSampler, build_judge_data, judge_items, split_items

COLS = ["sample_id", "unit_id", "label", "voice", "speaker", "voice_id", "split", "voice_role", "params",
        "start_ms", "end_ms", "source_sample", "sr", "dur_ms", "file", "run_id"]


def _wav(path, ms, sr=22050):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.random.default_rng(0).normal(0, 0.1, int(sr * ms / 1000)) * 32767).astype(np.int16).tobytes())


def _index(d, rows):
    d.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(COLS)]
    for r in rows:
        r = {**r, "params": '"' + json.dumps(r["params"]).replace('"', '""') + '"'}
        lines.append("\t".join(str(r.get(c, "")) for c in COLS))
    (d / "index.tsv").write_text("\n".join(lines) + "\n")


@pytest.fixture()
def roots(tmp_path):
    au, lx = tmp_path / "audios", tmp_path / "lexicon"
    (lx / "es").mkdir(parents=True)
    (lx / "es" / "vocab.tsv").write_text("word_id\tword\tphonemes\tn_letters\tn_phonemes\tzipf\tsplit\n"
                                         "w_0001\tpaz\tp a s\t3\t3\t5\ttrain\nw_0002\tsol\ts o l\t3\t3\t5\ttest\n"
                                         "w_0003\tmar\tm a ɾ\t3\t3\t5\tval\n")
    words, cuts, pool = [], [], []
    for voice, role in (("A", "train"), ("B", "train"), ("C", "test")):
        for wid in ("w_0001", "w_0002"):
            for k in range(5):
                f = f"{wid}/{voice}__v0{k}.wav"
                _wav(au / "es" / "words" / f, 300 + 10 * k)
                words.append({"sample_id": f[:-4], "unit_id": wid, "label": wid, "voice_id": voice, "voice_role": role,
                              "split": "train", "params": {"k": k}, "dur_ms": 300 + 10 * k, "file": f})
        for k in range(5):
            for pos, lab in enumerate(("p", "a")):
                f = f"ph_{pos}/w_0001__{voice}__v0{k}__0{pos}.wav"
                _wav(au / "es" / "phonemes" / f, 80)
                cuts.append({"sample_id": f[:-4], "unit_id": f"ph_{pos}", "label": lab, "voice_id": voice, "voice_role": role,
                             "split": "train", "params": {"k": k}, "dur_ms": 80, "file": f, "source_sample": f"w_0001/{voice}__v0{k}"})
            f = f"ph_9/x_0001__{voice}__v0{k}__00.wav"
            _wav(au / "es" / "phonemes_pool" / f, 90)
            pool.append({"sample_id": f[:-4], "unit_id": "ph_9", "label": "ɲ", "voice_id": voice, "voice_role": role,
                         "split": "pool_extra", "params": {"k": k}, "dur_ms": 90, "file": f, "source_sample": f"x_0001/{voice}__v0{k}"})
    _index(au / "es" / "words", words)
    _index(au / "es" / "phonemes", cuts)
    _index(au / "es" / "phonemes_pool", pool)
    return au, lx


def test_particion_por_voz_y_variacion(roots):
    au, _ = roots
    sp = split_items(judge_items("es", "phonemes", au))
    assert {it.voice_id for it in sp["test"]} == {"C"}
    assert {it.variation for it in sp["val"]} == {4} and {it.voice_id for it in sp["val"]} == {"A", "B"}
    assert {it.variation for it in sp["train"]} == {0, 1, 2, 3}
    # el pool entra en las tres particiones (también en test, con la voz no vista)
    assert sum(it.label == "ɲ" for it in sp["test"]) == 5
    sin_pool = judge_items("es", "phonemes", au, include_pool=False)
    assert "ɲ" not in {it.label for it in sin_pool}


def test_juez_de_palabras_conoce_todo_el_vocabulario(roots):
    au, lx = roots
    classes, loaders, summary = build_judge_data("es", "words", batch_size=4, num_workers=0, root=au, lexicon_root=lx)
    # w_0003 no tiene audio pero es una palabra que el niño conoce: es clase igual
    assert classes == ["w_0001", "w_0002", "w_0003"]
    assert summary["n"] == {"train": 16, "val": 4, "test": 10}
    assert summary["voices"]["test"] == ["C"] and summary["indexes_sha256"]["words"]
    b = next(iter(loaders["val"]))
    assert all(w.dtype == torch.float32 for w in b["waveforms"])
    assert len(b["waveforms"][0]) == pytest.approx(16000 * 0.34, abs=2)  # 22050 Hz → 16 kHz


def test_juez_de_fonemas_trae_sus_clases(roots):
    au, lx = roots
    classes, _, summary = build_judge_data("es", "phonemes", num_workers=0, root=au, lexicon_root=lx)
    assert classes == ["a", "p", "ɲ"] and summary["n_pool"] == 15


def test_lotes_de_duracion_parecida():
    dur = list(range(100))
    s = LengthBatchSampler(dur, batch_size=10, shuffle=False)
    assert [b[0] for b in s] == list(range(0, 100, 10))
    s = LengthBatchSampler(np.random.default_rng(1).permutation(1000), batch_size=10, shuffle=True, seed=3, block=5)
    batches = list(s)
    assert sorted(i for b in batches for i in b) == list(range(1000)) and len(batches) == len(s)
    # dentro de cada bloque de 5 lotes se ordena por duración: cada lote cubre ~1/5 del rango
    # (~200), contra ~820 de un lote de 10 al azar
    rango = lambda bs: np.median([np.ptp([s.durations[i] for i in b]) for b in bs])  # noqa: E731
    azar = np.random.default_rng(0).permutation(1000).reshape(-1, 10)
    assert rango(batches) < 0.4 * rango(azar)
    assert [b for b in LengthBatchSampler(dur, 10, True, seed=3)] != batches[:10]


def test_informe_del_juez():
    from training.runner import judge_report

    pred = {"y_true": [0, 0, 1, 1, 2, 2], "y_pred": [0, 1, 1, 1, 2, 0],
            "meta": [{"voice_id": v} for v in "AABBCC"]}
    r = judge_report(pred, ["a", "b", "c"])
    assert r["accuracy"] == pytest.approx(4 / 6) and r["chance"] == pytest.approx(1 / 3)
    assert r["per_class"]["a"] == {"accuracy": 0.5, "n": 2}
    assert r["per_voice"]["B"]["accuracy"] == 1.0
    assert {(c["true"], c["pred"]) for c in r["top_confusions"]} == {("a", "b"), ("c", "a")}


def test_tinyears_usa_el_largo_real():
    from models import TinyEars

    m = TinyEars(3).eval()
    assert m.frame_lengths(torch.tensor([8000, 32000])).tolist() == [7, 26]
    x = torch.randn(2, 32000)
    with torch.no_grad():
        a, _ = m(x, torch.tensor([32000, 32000]))
        b, _ = m(x)
        c, _ = m(x, torch.tensor([32000, 8000]))
    assert torch.allclose(a, b, atol=1e-5)  # sin relleno, igual que antes
    assert not torch.allclose(c[1], b[1], atol=1e-3)  # con largo, el promedio ignora el final
