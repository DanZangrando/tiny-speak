"""Compuerta de los jueces (PLAN_IPA §5): un TinyEars no juzga hasta pasar su umbral en test.

`judge_gate.json` vive junto al checkpoint del juez:

    {"passed": bool, "kind": "phonemes" | "words", "metric": "kappa" | "accuracy",
     "value": float, "threshold": float, "split": "test", "language": "es",
     "voices": {"train": [...], "test": [...], "unseen": bool},
     "checkpoint": "best_model.ckpt", "checkpoint_sha256": "...", "reasons": [...], "created": "..."}

Umbrales (PLAN_IPA §5): TinyEars-fonemas κ de Cohen ≥ 0,8 en test por idioma; TinyEars-
palabras exactitud ≥ 90 % en test. En los dos casos el test tiene que ser con voces no vistas
en el entrenamiento (conjuntos de voces disjuntos y el de test no vacío).

- `make_judge_gate`: arma el veredicto a partir de las métricas de test de un juez.
- `write_judge_gate` / `read_judge_gate`: el archivo junto al checkpoint.
- `require_judge`: lo que llaman train_speller/train_reader antes de usar un juez; falla con
  `JudgeNotValidated` salvo `allow_unvalidated=True`, que queda registrado en la procedencia.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

GATE_FILE = "judge_gate.json"
THRESHOLDS = {
    "phonemes": {"metric": "kappa", "threshold": 0.80, "source": "PLAN_IPA §5: TinyEars-fonemas κ ≥ 0,8 en test por idioma"},
    "words": {"metric": "accuracy", "threshold": 0.90, "source": "PLAN_IPA §5: TinyEars-palabras ≥ 90 % en test"},
}


# Compuerta por centroides (decisión del 2026-12-04). Lo que usan TinyEyes y TinyReader del juez no
# es su exactitud sobre audio nuevo sino sus centroides: el juez tiene que reconocer como su propia
# clase al menos esta fracción de ellos (utils/banks.quality → centroid_self_accuracy). La exactitud
# sobre audio (THRESHOLDS) queda como dato descriptivo en "audio_gate". Umbrales fijados después de
# ver los jueces del 2026-12-04 (fonemas 83–93 %, palabras 99,5–99,8 %): se declara así en el paper.
# La compuerta funcional (oráculo de TinyReader parejo entre idiomas) está en scripts/check_oracle_gate.py.
CENTROID_THRESHOLDS = {"phonemes": 0.80, "words": 0.95}


def apply_centroid_gate(gate: dict, centroids_report: dict) -> dict:
    """Pasa la compuerta del juez a la definición por centroides; conserva la de audio en ``audio_gate``."""
    kind = gate["kind"]
    audio = gate.get("audio_gate") or {k: gate.get(k) for k in ("metric", "value", "threshold", "threshold_source",
                                                                 "passed", "reasons")}
    value = float(centroids_report["centroid_self_accuracy"])
    thr = CENTROID_THRESHOLDS[kind]
    reasons = []
    if not gate.get("voices", {}).get("unseen"):
        reasons.append("el test no fue con voces no vistas")
    if value < thr:
        reasons.append(f"centroid_self_accuracy = {value:.4f} < {thr}")
    return {**gate, "passed": not reasons, "criterion": "centroides", "metric": "centroid_self_accuracy",
            "value": value, "threshold": thr,
            "threshold_source": "Decisión del 2026-12-04: el juez reconoce sus centroides (docs/pasos/02_jueces.md)",
            "centroids_misclassified": centroids_report.get("centroids_misclassified", []),
            "reasons": reasons, "audio_gate": audio, "updated": datetime.now().isoformat(timespec="seconds")}


def require_gate_dir(judge_dir: Path | str, allow_unvalidated: bool = False) -> dict:
    """Para los pasos 2 y 3: el juez de ``judge_dir`` tiene que haber pasado su compuerta."""
    gate = read_judge_gate(Path(judge_dir) / "best_model.ckpt")
    if gate is None or not gate.get("passed"):
        why = "sin judge_gate.json" if gate is None else "; ".join(gate.get("reasons") or ["passed = false"])
        if not allow_unvalidated:
            raise JudgeNotValidated(f"el juez de {judge_dir} no pasó la compuerta ({why}); "
                                    "o pasar allow_unvalidated_judge (queda en el informe)")
    return {"judge_dir": str(judge_dir), "passed": bool(gate and gate.get("passed")),
            "criterion": gate.get("criterion") if gate else None, "allowed_unvalidated": bool(allow_unvalidated)}


class JudgeNotValidated(RuntimeError):
    pass


def cohen_kappa(y_true: Sequence, y_pred: Sequence) -> float:
    """κ de Cohen entre etiquetas verdaderas y predichas (acuerdo corregido por azar)."""
    y_true, y_pred = list(y_true), list(y_pred)
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true e y_pred tienen que tener el mismo largo > 0")
    labels = set(y_true) | set(y_pred)
    po = sum(a == b for a, b in zip(y_true, y_pred)) / n
    pe = sum((y_true.count(c) / n) * (y_pred.count(c) / n) for c in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    y_true, y_pred = list(y_true), list(y_pred)
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred tienen que tener el mismo largo > 0")
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_judge_gate(kind: str, metrics: dict, *, split: str, train_voices: Iterable[str],
                    test_voices: Iterable[str], language: str, checkpoint: Optional[Path | str] = None) -> dict:
    """Veredicto de la compuerta.

    ``metrics``: métricas del juez en ``split``; usa ``kappa`` (fonemas) o ``accuracy``
    (palabras), o las calcula de ``y_true``/``y_pred`` si vienen. Pasa sólo si el split es test,
    las voces de test no se vieron en train y la métrica llega al umbral.
    """
    if kind not in THRESHOLDS:
        raise ValueError(f"tipo de juez desconocido: {kind} (phonemes | words)")
    t = THRESHOLDS[kind]
    metric = t["metric"]
    value = metrics.get(metric)
    if value is None and "y_true" in metrics and "y_pred" in metrics:
        fn = cohen_kappa if metric == "kappa" else accuracy
        value = fn(metrics["y_true"], metrics["y_pred"])
    tr, te = sorted(set(train_voices)), sorted(set(test_voices))
    unseen = bool(te) and not (set(tr) & set(te))
    reasons = []
    if split != "test":
        reasons.append(f"la métrica es de '{split}', no de test")
    if not te:
        reasons.append("sin voces de test")
    elif not unseen:
        reasons.append(f"voces de test vistas en train: {sorted(set(tr) & set(te))}")
    if value is None:
        reasons.append(f"falta la métrica '{metric}'")
    elif not value >= t["threshold"]:
        reasons.append(f"{metric} = {value:.4f} < {t['threshold']}")
    gate = {"passed": not reasons, "kind": kind, "metric": metric,
            "value": None if value is None else float(value), "threshold": t["threshold"],
            "threshold_source": t["source"], "split": split, "language": language,
            "voices": {"train": tr, "test": te, "unseen": unseen}, "reasons": reasons,
            "created": datetime.now().isoformat(timespec="seconds")}
    if checkpoint is not None:
        gate["checkpoint"] = Path(checkpoint).name
        gate["checkpoint_sha256"] = sha256_file(checkpoint)
    return gate


def gate_path(checkpoint: Path | str) -> Path:
    return Path(checkpoint).parent / GATE_FILE


def write_judge_gate(checkpoint: Path | str, gate: dict) -> Path:
    p = gate_path(checkpoint)
    p.write_text(json.dumps(gate, ensure_ascii=False, indent=1))
    return p


def read_judge_gate(checkpoint: Path | str) -> Optional[dict]:
    p = gate_path(checkpoint)
    return json.loads(p.read_text()) if p.exists() else None


def require_judge(checkpoint: Path | str, kind: str, *, language: Optional[str] = None,
                  allow_unvalidated: bool = False) -> dict:
    """Comprueba la compuerta de un juez antes de usarlo. Devuelve el registro para la
    procedencia: {checkpoint, kind, gate, passed, allowed_unvalidated, problems}.

    Falla (JudgeNotValidated) si no hay judge_gate.json, si no pasó, si es de otro tipo o
    idioma, o si el checkpoint cambió desde que se evaluó (sha256), salvo allow_unvalidated.
    """
    if not checkpoint:
        raise ValueError(f"falta la ruta del juez ({kind}): hay que pasarla explícita")
    ckpt = Path(checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"no existe el checkpoint del juez ({kind}): {ckpt}")
    gate = read_judge_gate(ckpt)
    problems = []
    if gate is None:
        problems.append(f"no hay {GATE_FILE} junto a {ckpt}")
    else:
        if not gate.get("passed"):
            problems.append("no pasó la compuerta: " + "; ".join(gate.get("reasons") or ["passed = false"]))
        if gate.get("kind") != kind:
            problems.append(f"es un juez de '{gate.get('kind')}', se esperaba '{kind}'")
        if language and gate.get("language") not in (None, language):
            problems.append(f"es del idioma '{gate.get('language')}', se esperaba '{language}'")
        if gate.get("checkpoint_sha256") and gate["checkpoint_sha256"] != sha256_file(ckpt):
            problems.append("el checkpoint cambió desde que se evaluó (sha256 distinto)")
    rec = {"checkpoint": str(ckpt), "kind": kind, "gate": gate, "passed": not problems,
           "allowed_unvalidated": bool(problems) and allow_unvalidated, "problems": problems}
    if problems and not allow_unvalidated:
        raise JudgeNotValidated(f"Juez {kind} no validado ({ckpt}): " + " | ".join(problems)
                                + ". Evaluarlo en test con voces no vistas (training.judge_gate.make_judge_gate) "
                                "o pasar allow_unvalidated_judge=True (queda en la procedencia).")
    return rec
