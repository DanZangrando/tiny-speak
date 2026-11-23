"""utils/alignment_check.py — Error de límites de fonema de Piper contra un alineador independiente.

Versión reutilizable de `scripts/validate_piper_alignment.py` (PLAN_DATOS.md §6) para
correr en cada generación sobre una muestra de palabras.

Alineador: wav2vec2-xlsr-53-espeak-cv-ft (reconocedor CTC de fonemas de espeak) con
alineación forzada (`torchaudio.functional.forced_align`) sobre la secuencia conocida.
Resolución de 20 ms. Su piso medido sobre audio de espeak con límites exactos fue de 27 ms
de error absoluto mediano: diferencias por debajo de eso no se pueden leer.

Error = límite de Piper − límite del alineador, sólo límites internos (el inicio del
primer fonema incluye el silencio inicial). En oclusivas se espera un sesgo de ≈ −40 ms:
Piper (y nuestra convención) empiezan en el cierre, el alineador en la explosión.

`boundary_errors` y `summarize` son puras: reciben cualquier `aligner(audio, sr, phonemes)`
que devuelva los inicios en segundos (o None si no puede), así se prueban con dobles.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from utils.piper_synth import phone_class

MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
# Revisión fija (commit del repo en el Hub; es el snapshot de refs/main en ~/.cache/huggingface
# cuando se midió el piso de 27 ms). Cambiarla cambia el alineador: se registra en cada salida.
MODEL_REVISION = "2c733782da5604684829819a5eb744c193fe9398"
SR = 16000
FRAME_S = 0.02  # paso de wav2vec2: 320 muestras a 16 kHz

Aligner = Callable[[np.ndarray, int, Sequence[str]], Optional[list]]


def to_tokens(phoneme: str, vocab: dict) -> Optional[list]:
    """Fonema → ids del vocabulario del modelo (sin acento; partición greedy por el más largo)."""
    ph = phoneme.replace("ˈ", "").replace("ˌ", "")
    out, i = [], 0
    while i < len(ph):
        for j in range(len(ph), i, -1):
            if ph[i:j] in vocab:
                out.append(vocab[ph[i:j]])
                i = j
                break
        else:
            return None
    return out


class Wav2Vec2Aligner:
    """Carga el modelo bajo demanda. `device=None` → cuda si hay."""

    def __init__(self, device: Optional[str] = None, model_name: str = MODEL, revision: str = MODEL_REVISION):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        from huggingface_hub import hf_hub_download

        warnings.filterwarnings("ignore", category=UserWarning)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feat = Wav2Vec2FeatureExtractor.from_pretrained(model_name, revision=revision)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name, revision=revision, use_safetensors=False)
        self.model = self.model.to(self.device).eval()
        self.vocab = json.loads(Path(hf_hub_download(model_name, "vocab.json", revision=revision)).read_text())
        self.blank = self.vocab["<pad>"]
        self.model_name = model_name
        self.revision = revision

    def __call__(self, audio: np.ndarray, sr: int, phonemes: Sequence[str]) -> Optional[list]:
        import torch
        import torchaudio.functional as AF

        groups = [to_tokens(p, self.vocab) for p in phonemes]
        if any(g is None or not g for g in groups):
            return None
        wav = AF.resample(torch.from_numpy(np.asarray(audio, np.float32)), sr, SR)
        inputs = self.feat(wav.numpy(), sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        with torch.inference_mode():
            log_probs = torch.log_softmax(self.model(inputs).logits, dim=-1)
        targets = torch.tensor([[t for g in groups for t in g]], dtype=torch.int32, device=self.device)
        if targets.shape[1] > log_probs.shape[1]:
            return None
        labels, scores = AF.forced_align(log_probs, targets, blank=self.blank)
        spans = AF.merge_tokens(labels[0], scores[0].exp(), blank=self.blank)
        starts, k = [], 0
        for g in groups:
            starts.append(spans[k].start * FRAME_S)
            k += len(g)
        return starts


def boundary_errors(items: Sequence[dict], aligner: Aligner) -> tuple[list, list]:
    """Errores de límite por fonema.

    `items`: [{"voice", "unit_id", "phonemes": [..], "starts_ms": [..], "audio", "sr"}].
    Devuelve (filas, salteadas).
    """
    rows, skipped = [], []
    for it in items:
        starts = aligner(it["audio"], it["sr"], it["phonemes"])
        if starts is None:
            skipped.append({"voice": it["voice"], "unit_id": it["unit_id"], "phonemes": list(it["phonemes"])})
            continue
        for p, src_ms, al_s in list(zip(it["phonemes"], it["starts_ms"], starts))[1:]:
            rows.append({"voice": it["voice"], "unit_id": it["unit_id"], "phoneme": p,
                         "class": phone_class(p), "source_ms": float(src_ms),
                         "aligner_ms": float(al_s) * 1000, "error_ms": float(src_ms) - float(al_s) * 1000})
    return rows, skipped


def _stats(e: np.ndarray) -> dict:
    if e.size == 0:
        return {"n": 0}
    a = np.abs(e)
    return {"n": int(e.size), "sesgo_ms": round(float(np.median(e)), 1),
            "error_abs_mediano_ms": round(float(np.median(a)), 1),
            "dentro_20ms": round(float((a <= 20).mean()), 3),
            "dentro_40ms": round(float((a <= 40).mean()), 3)}


def summarize(rows: Sequence[dict]) -> dict:
    """Resumen total, por voz y por clase (y total sin oclusivas, que tienen el sesgo de convención)."""
    e = np.array([r["error_ms"] for r in rows], float)
    out = {"total": _stats(e),
           "sin_oclusivas": _stats(np.array([r["error_ms"] for r in rows
                                             if r["class"] not in ("oclusiva", "africada")], float)),
           "por_voz": {}, "por_clase": {}}
    for key, col in (("por_voz", "voice"), ("por_clase", "class")):
        for v in sorted({r[col] for r in rows}):
            out[key][v] = _stats(np.array([r["error_ms"] for r in rows if r[col] == v], float))
    return out


def run_check(items: Sequence[dict], aligner: Optional[Aligner] = None, device: Optional[str] = None) -> dict:
    """Corre la validación completa. Sin `aligner`, carga wav2vec2 (GPU si hay)."""
    if aligner is None:
        aligner = Wav2Vec2Aligner(device=device)
    rows, skipped = boundary_errors(items, aligner)
    return {"aligner": getattr(aligner, "model_name", type(aligner).__name__),
            "aligner_revision": getattr(aligner, "revision", None),
            "piso_alineador_ms": 27.0,
            "nota": "Error = Piper − wav2vec2, límites internos. Oclusivas: sesgo esperado ≈ −40 ms "
                    "(convención cierre+explosión vs explosión). Piso del alineador sobre espeak: 27 ms.",
            "n_items": len(items), "n_skipped": len(skipped),
            "summary": summarize(rows), "skipped": skipped, "rows": rows}
