"""Datos de los jueces desde el audio de Piper (training/piper_dataset.py) y el informe de test
(training/runner.judge_report), con un índice de juguete en tmp_path: sin GPU ni data/."""
from __future__ import annotations

import json
import shutil
import wave
from collections import Counter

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


def test_cmvn_saca_el_volumen_y_deja_el_relleno_en_cero():
    from models import TinyEars

    m = TinyEars(3, cmvn=True).eval()
    x = torch.randn(2, 16000)
    with torch.no_grad():
        a, _ = m(x, torch.tensor([16000, 16000]))
        b, _ = m(x * 0.1, torch.tensor([16000, 16000]))  # mismo audio, 20 dB más bajo
        lm = m.log_mel(x, torch.tensor([16000, 8000]))
    assert torch.allclose(a, b, atol=1e-3)
    assert (lm[1, :, 51:] == 0).all()  # 8000 muestras = 51 cuadros reales
    assert lm[0].mean(-1).abs().max() < 1e-4 and (lm[0].std(-1, unbiased=False) - 1).abs().max() < 1e-2


def test_spec_augment_solo_al_entrenar():
    from models import TinyEars

    m = TinyEars(3, cmvn=True, spec_augment={"freq": 20, "time": 10, "n": 2})
    x = torch.randn(1, 16000)
    torch.manual_seed(0)
    m.train()
    tapado = (m.log_mel(x) == 0).float().mean()
    m.eval()
    assert tapado > 0 and (m.log_mel(x) == 0).float().mean() == 0


def test_perturbacion_de_velocidad_solo_en_train(roots):
    au, lx = roots
    _, loaders, summary = build_judge_data("es", "words", batch_size=50, num_workers=0, root=au, lexicon_root=lx,
                                           speed_perturb=(0.8, 1.2))
    assert summary["speed_perturb"] == [0.8, 1.2]
    assert loaders["val"].dataset.speed_perturb is None and loaders["test"].dataset.speed_perturb is None
    torch.manual_seed(0)
    lens = {len(loaders["train"].dataset[0]["waveform"]) for _ in range(8)}
    assert len(lens) > 1  # el largo cambia con el factor
    assert all(16000 * 0.3 / 1.25 < n < 16000 * 0.3 / 0.75 for n in lens)


def test_normalizacion_por_hablante(roots):
    from training.audio_module import TinyEarsLightning
    from training.piper_dataset import voice_norm_stats

    au, _ = roots
    stats = voice_norm_stats("es", n_words=3, root=au)
    assert sorted(stats) == ["A", "B", "C"]  # también la voz de test, sólo con su audio
    assert len(stats["A"][0]) == 80 and min(stats["A"][1]) > 0
    m = TinyEarsLightning(["a", "b"], voice_norm={"A": [[1.0] * 80, [2.0] * 80]}).eval()
    w = [torch.randn(4000)]
    mean, std = m._norm_for(["A"])
    assert mean.shape == (1, 80) and float(std[0, 0]) == 2.0
    with torch.no_grad():
        assert not torch.allclose(m(w, ["A"]), m(w))
    with pytest.raises(KeyError, match="Z"):
        m._norm_for(["Z"])


def test_mswc_suma_hablantes_reales_al_juez_de_palabras(roots):
    from training.piper_dataset import voice_group

    au, lx = roots
    rows = []
    for spk, role in (("s1", "train"), ("s2", "train"), ("s3", "val"), ("s4", "test")):
        f = f"w_0003/mswc_{spk}.wav"
        _wav(au / "es" / "mswc_words" / f, 250, sr=16000)
        rows.append({"sample_id": f[:-4], "unit_id": "w_0003", "label": "mar", "voice_id": f"mswc:{spk}", "voice_role": role,
                     "split": "val", "params": {"gender": "MALE"}, "dur_ms": 250, "file": f})
    _index(au / "es" / "mswc_words", rows)
    _, _, sin = build_judge_data("es", "words", num_workers=0, root=au, lexicon_root=lx)
    _, loaders, con = build_judge_data("es", "words", num_workers=0, root=au, lexicon_root=lx, include_mswc=True)
    assert sin["n_mswc"] == {"train": 0, "val": 0, "test": 0}
    assert con["n_mswc"] == {"train": 2, "val": 1, "test": 1}
    assert con["n"]["train"] == sin["n"]["train"] + 2 and con["voices"]["test"] == ["C", "mswc test (1 hablantes)"]
    assert voice_group("mswc:s1") == "mswc" and voice_group("C") == "C"


def test_igualar_mswc_entre_idiomas():
    from training.piper_dataset import Item, cap_mswc_train

    def it(w, spk, role="train"):
        return Item(path=f"{w}/{spk}", label=w, voice_id=f"mswc:{spk}", voice_role=role, variation=0, unit_id=w, source=w)

    items = ([it("a", f"s{i % 3}") for i in range(9)] + [it("b", f"s{i}") for i in range(4)] + [it("c", "s0")]
             + [it("a", "t1", "test")]
             + [Item(path="p", label="c", voice_id="piperA", voice_role="train", variation=0, unit_id="c", source="c")])
    out = cap_mswc_train(items, [3, 2, 0])
    tr = [x for x in out if x.voice_id.startswith("mswc:") and x.voice_role == "train"]
    # a (9 clips) → 3, b (4) → 2, c (1) → 0; test y Piper intactos
    assert Counter(x.unit_id for x in tr) == {"a": 3, "b": 2}
    assert len({x.voice_id for x in tr if x.unit_id == "a"}) == 3  # primero un clip por hablante
    assert sum(x.voice_role == "test" for x in out) == 1 and any(x.voice_id == "piperA" for x in out)
    # con hablantes elegidos, los clips de train de otros hablantes se descartan antes de recortar
    out = cap_mswc_train(items, [3, 2, 0], speakers=["mswc:s0", "mswc:s1"])
    tr = [x for x in out if x.voice_id.startswith("mswc:") and x.voice_role == "train"]
    assert {x.voice_id for x in tr} == {"mswc:s0", "mswc:s1"} and Counter(x.unit_id for x in tr) == {"a": 3, "b": 2}


def test_fonemas_de_mswc_se_recortan_del_clip(roots):
    from training.piper_dataset import JudgeAudioDataset, equate_mswc_phonemes, slice_cut

    au, lx = roots
    words, cuts = [], []
    for spk, role in (("s1", "train"), ("s2", "train"), ("s3", "test")):
        f = f"w_0001/mswc_{spk}.wav"
        _wav(au / "es" / "mswc_words" / f, 400, sr=16000)
        words.append({"sample_id": f[:-4], "unit_id": "w_0001", "label": "paz", "voice_id": f"mswc:{spk}", "voice_role": role,
                      "split": "train", "params": {}, "dur_ms": 400, "file": f})
        for pos, (lab, s, e) in enumerate((("p", 0, 100), ("a", 100, 180))):
            cuts.append({"sample_id": f"ph_{pos}/{spk}__{pos:02d}", "unit_id": f"ph_{pos}", "label": lab,
                         "voice_id": f"mswc:{spk}", "voice_role": role, "split": "train", "params": {},
                         "start_ms": s, "end_ms": e, "source_sample": f[:-4], "dur_ms": e - s, "file": "../mswc_words/" + f})
    _index(au / "es" / "mswc_words", words)
    _index(au / "es" / "mswc_phonemes", cuts)
    items = [it for it in judge_items("es", "phonemes", au, include_mswc=True) if it.voice_id.startswith("mswc:")]
    assert len(items) == 6 and all(it.path.endswith(".wav") and "mswc_phonemes" not in it.path for it in items)
    a = next(it for it in items if it.label == "p" and it.voice_id == "mswc:s1")
    ds = JudgeAudioDataset([a], ["a", "p"])
    assert len(ds[0]["waveform"]) == 16000 * 120 // 1000  # 0–100 ms + 20 ms de margen (el inicio no baja de 0)
    assert len(slice_cut(np.zeros(16000, np.float32), 16000, 500, 510)) == 16000 * 60 // 1000  # mínimo 60 ms
    # igualado: sólo los cortes de los clips de train que se queda el juez de palabras
    eq = {"speakers": ["mswc:s1"], "profile": [1, 0, 0]}
    kept = equate_mswc_phonemes(judge_items("es", "phonemes", au, include_mswc=True), "es", eq, au)
    ms = [it for it in kept if it.voice_id.startswith("mswc:")]
    assert {(it.voice_id, it.voice_role) for it in ms} == {("mswc:s1", "train"), ("mswc:s3", "test")}


def test_igualar_mswc_por_rol_y_cortes(roots):
    """Igualación de val/test (por rol) y del total de cortes de fonema entre dos idiomas."""
    from training.piper_dataset import equate_mswc

    au, lx = roots
    shutil.copytree(lx / "es", lx / "xx")
    for kind in ("words", "phonemes"):
        shutil.copytree(au / "es" / kind, au / "xx" / kind)
    for lang, n_spk in (("es", 3), ("xx", 2)):
        words, cuts = [], []
        for k in range(n_spk):
            for role in ("train", "test"):
                spk = f"{role}{k}"
                f = f"w_0001/mswc_{spk}.wav"
                _wav(au / lang / "mswc_words" / f, 300, sr=16000)
                words.append({"sample_id": f[:-4], "unit_id": "w_0001", "label": "paz", "voice_id": f"mswc:{spk}",
                              "voice_role": role, "split": "train", "params": {}, "dur_ms": 300, "file": f})
                n_cuts = 3 if lang == "es" else 2  # el filtro deja más fonemas en es
                for pos in range(n_cuts):
                    cuts.append({"sample_id": f"ph/{spk}__{pos:02d}", "unit_id": "ph", "label": "a", "voice_id": f"mswc:{spk}",
                                 "voice_role": role, "split": "train", "params": {}, "start_ms": 10 * pos,
                                 "end_ms": 10 * pos + 10, "source_sample": f[:-4], "dur_ms": 10, "file": "../mswc_words/" + f})
        _index(au / lang / "mswc_words", words)
        _index(au / lang / "mswc_phonemes", cuts)
    eq = equate_mswc(["es", "xx"], au, lx, roles=("train", "test"), phonemes=True)
    for role in ("train", "test"):
        assert len(eq["es"]["roles"][role]["speakers"]) == len(eq["xx"]["roles"][role]["speakers"]) == 2
        # xx: 2 clips × 2 cortes = 4 (el mínimo); es se queda con clips enteros sin pasarse: 1 × 3
        assert eq["xx"]["roles"][role]["phoneme_cuts"] == 4 and eq["es"]["roles"][role]["phoneme_cuts"] == 3
    assert eq["es"]["speakers"] == eq["es"]["roles"]["train"]["speakers"]


def test_aumento_ruido_y_tono():
    from training.piper_dataset import augment_waveform

    sr = 16000
    x = torch.from_numpy(np.sin(2 * np.pi * 200 * np.arange(sr // 2) / sr).astype(np.float32))
    rng = np.random.default_rng(0)
    y = augment_waveform(x, sr, {"noise_snr_db": [10, 10], "p_noise": 1.0}, rng)
    snr = 10 * np.log10(float((x ** 2).mean()) / float(((y - x) ** 2).mean()))
    assert y.shape == x.shape and abs(snr - 10) < 0.5
    z = augment_waveform(x, sr, {"pitch_semitones": [12, 12], "p_pitch": 1.0}, rng)
    spec = np.abs(np.fft.rfft(z.numpy()))
    assert z.shape == x.shape and abs(np.argmax(spec) * sr / len(z) - 400) < 10  # una octava arriba
    assert torch.equal(augment_waveform(x, sr, {}, rng), x)
