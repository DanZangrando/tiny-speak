"""Compuerta de los jueces (training/judge_gate.py) y su uso en training/runner.py, con dobles."""
import json
import types

import pytest

from training import judge_gate as J
from training import runner


def test_kappa_and_accuracy():
    assert J.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert J.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert J.accuracy([1, 2, 3, 4], [1, 2, 3, 0]) == 0.75


def test_make_gate_thresholds_split_and_voices():
    ok = J.make_judge_gate("phonemes", {"kappa": 0.85}, split="test", train_voices=["a", "b"],
                           test_voices=["c"], language="es")
    assert ok["passed"] and ok["metric"] == "kappa" and ok["threshold"] == 0.8 and ok["voices"]["unseen"]
    low = J.make_judge_gate("phonemes", {"kappa": 0.79}, split="test", train_voices=["a"], test_voices=["c"],
                            language="es")
    assert not low["passed"]
    val = J.make_judge_gate("words", {"accuracy": 0.95}, split="val", train_voices=["a"], test_voices=["c"],
                            language="es")
    assert not val["passed"] and "val" in val["reasons"][0]
    seen = J.make_judge_gate("words", {"accuracy": 0.95}, split="test", train_voices=["a", "c"],
                             test_voices=["c"], language="es")
    assert not seen["passed"] and not seen["voices"]["unseen"]
    from_labels = J.make_judge_gate("words", {"y_true": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                                              "y_pred": [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]},
                                    split="test", train_voices=["a"], test_voices=["b"], language="fr")
    assert from_labels["value"] == 0.9 and from_labels["passed"]


def _judge(tmp_path, kind="phonemes", passed=True, lang="es"):
    d = tmp_path / kind
    d.mkdir()
    ckpt = d / "best_model.ckpt"
    ckpt.write_bytes(b"pesos")
    m = {"kappa": 0.9 if passed else 0.5} if kind == "phonemes" else {"accuracy": 0.95 if passed else 0.5}
    J.write_judge_gate(ckpt, J.make_judge_gate(kind, m, split="test", train_voices=["a"], test_voices=["b"],
                                               language=lang, checkpoint=ckpt))
    return ckpt


def test_require_judge(tmp_path):
    ok = _judge(tmp_path)
    assert J.require_judge(ok, "phonemes", language="es")["passed"]
    with pytest.raises(J.JudgeNotValidated):
        J.require_judge(ok, "words", language="es")  # otro tipo
    with pytest.raises(J.JudgeNotValidated):
        J.require_judge(ok, "phonemes", language="fr")  # otro idioma
    bad = _judge(tmp_path, "words", passed=False)
    with pytest.raises(J.JudgeNotValidated):
        J.require_judge(bad, "words")
    rec = J.require_judge(bad, "words", allow_unvalidated=True)
    assert rec["allowed_unvalidated"] and not rec["passed"]
    ok.write_bytes(b"otros pesos")  # el checkpoint cambió después de evaluarlo
    with pytest.raises(J.JudgeNotValidated, match="sha256"):
        J.require_judge(ok, "phonemes")
    lone = tmp_path / "solo.ckpt"
    lone.write_bytes(b"x")
    with pytest.raises(J.JudgeNotValidated, match="judge_gate.json"):
        J.require_judge(lone, "phonemes")


def test_runner_checks_judges_before_loading_data(tmp_path):
    ph = _judge(tmp_path, "phonemes")
    words_bad = _judge(tmp_path, "words", passed=False)
    _, recs = runner.check_judges("es", str(ph), {"training_phase": "g2p", "use_two_stage": True})
    assert recs[0]["kind"] == "phonemes" and recs[0]["passed"]
    # p2w con juez de palabras no aprobado: falla salvo permiso explícito
    with pytest.raises(J.JudgeNotValidated):
        runner.train_reader("es", str(words_bad), "rec.ckpt",
                            {"training_phase": "p2w", "use_two_stage": True, "phoneme_listener_ckpt": str(ph)})
    _, recs = runner.check_judges("es", str(words_bad), {"training_phase": "p2w", "use_two_stage": True,
                                                         "phoneme_listener_ckpt": str(ph)},
                                  allow_unvalidated_judge=True)
    assert recs[0]["allowed_unvalidated"] and recs[1]["passed"]
    # dos etapas sin ruta del juez de fonemas: no se busca best_model.ckpt sola
    with pytest.raises(ValueError, match="phoneme_listener_ckpt"):
        runner.check_judges("es", str(words_bad), {"training_phase": "p2w", "use_two_stage": True},
                            allow_unvalidated_judge=True)
    with pytest.raises(ValueError):
        runner.check_judges("es", "", {"training_phase": "g2p"})


def test_load_listener_has_no_silent_fallback(tmp_path):
    from training.reader_module import TinyReaderLightning

    fake = types.SimpleNamespace(class_names=["casa", "perro"])
    with pytest.raises(RuntimeError, match="no se usan las clases del lector"):
        TinyReaderLightning._load_listener(fake, str(tmp_path / "no_existe.ckpt"))


def test_compuerta_por_centroides():
    from training.judge_gate import apply_centroid_gate

    base = {"kind": "phonemes", "passed": False, "metric": "kappa", "value": 0.6, "threshold": 0.8,
            "voices": {"unseen": True}, "reasons": ["kappa = 0.6 < 0.8"]}
    g = apply_centroid_gate(base, {"centroid_self_accuracy": 0.83, "centroids_misclassified": [{"class": "u", "as": "o"}]})
    assert g["passed"] and g["criterion"] == "centroides" and g["audio_gate"]["value"] == 0.6
    assert not apply_centroid_gate(base, {"centroid_self_accuracy": 0.79})["passed"]
    assert not apply_centroid_gate({**base, "voices": {"unseen": False}}, {"centroid_self_accuracy": 0.99})["passed"]
    w = apply_centroid_gate({**base, "kind": "words"}, {"centroid_self_accuracy": 0.94})
    assert not w["passed"] and apply_centroid_gate(g, {"centroid_self_accuracy": 0.9})["audio_gate"]["value"] == 0.6
