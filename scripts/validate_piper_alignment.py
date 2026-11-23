"""Valida los límites de fonema de Piper con un alineador independiente.

Alineador: wav2vec2-xlsr-53-espeak-cv-ft (Xu, Baevski & Auli 2021), un reconocedor CTC de
fonemas de espeak, con alineación forzada (torchaudio.functional.forced_align) sobre la
secuencia de fonemas conocida. Resolución de 20 ms.

Primero se calibra el alineador sobre el audio de espeak-ng, cuyos límites son exactos
(eventos de fonema): ese error es el piso de la medida. Después se mide, con el mismo
alineador, cuánto se corren los límites de cada voz de Piper.

Uso: .venv/bin/python scripts/validate_piper_alignment.py experiments/pilot_piper
(lee segments.json y wav/ que escribe scripts/pilot_piper.py)
"""
import json
import sys
import warnings
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio.functional as AF
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor

MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
SR = 16000
FRAME_S = 0.02  # paso de wav2vec2: 320 muestras a 16 kHz

warnings.filterwarnings("ignore", category=UserWarning)


def load_wav(path):
    with wave.open(str(path)) as f:
        sr = f.getframerate()
        audio = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
    return AF.resample(torch.from_numpy(audio), sr, SR)


def to_tokens(phoneme, vocab):
    """Fonema de espeak → tokens del vocabulario del modelo (sin acento; partición greedy)."""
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


def align(model, feat, audio, token_groups, blank, device):
    inputs = feat(audio.numpy(), sampling_rate=SR, return_tensors="pt").input_values.to(device)
    with torch.inference_mode():
        log_probs = torch.log_softmax(model(inputs).logits, dim=-1)
    targets = torch.tensor([[t for g in token_groups for t in g]], dtype=torch.int32, device=device)
    labels, scores = AF.forced_align(log_probs, targets, blank=blank)
    spans = AF.merge_tokens(labels[0], scores[0].exp(), blank=blank)
    # Inicio de cada fonema = inicio del primer token de su grupo
    starts, k = [], 0
    for g in token_groups:
        starts.append(spans[k].start * FRAME_S)
        k += len(g)
    return starts


def main(pilot_dir):
    pilot = Path(pilot_dir)
    seg = pd.DataFrame(json.loads((pilot / "segments.json").read_text()))
    seg = seg[seg.source.isin(["espeak", "piper"])]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).to(device).eval()
    vocab = json.loads(Path(model.config.name_or_path).joinpath("vocab.json").read_text()) \
        if Path(model.config.name_or_path).exists() else None
    if vocab is None:
        from huggingface_hub import hf_hub_download
        vocab = json.loads(Path(hf_hub_download(MODEL, "vocab.json")).read_text())
    blank = vocab["<pad>"]

    rows, skipped = [], []
    for (lang, word, voice), x in seg.groupby(["lang", "word", "voice"], sort=False):
        x = x.sort_values("start_ms")
        groups = [to_tokens(p, vocab) for p in x.phoneme]
        if any(g is None for g in groups):
            skipped.append({"lang": lang, "word": word, "voice": voice,
                            "phonemes": [p for p, g in zip(x.phoneme, groups) if g is None]})
            continue
        name = "espeak" if voice == "espeak" else voice.replace("#", "_s")
        audio = load_wav(pilot / "wav" / f"{lang}_{word}_{name}.wav")
        starts = align(model, feat, audio, groups, blank, device)
        # Sólo límites internos: el inicio del primer fonema incluye el silencio inicial
        for (p, src_ms), w2v_s in list(zip(zip(x.phoneme, x.start_ms), starts))[1:]:
            rows.append({"lang": lang, "word": word, "voice": voice, "phoneme": p,
                         "source_ms": src_ms, "aligner_ms": w2v_s * 1000,
                         "error_ms": src_ms - w2v_s * 1000})

    df = pd.DataFrame(rows)
    df.to_csv(pilot / "boundary_errors.csv", index=False)
    summary = df.groupby("voice").error_ms.agg(
        n="size",
        sesgo_ms="median",
        error_abs_mediano_ms=lambda e: e.abs().median(),
        dentro_20ms=lambda e: (e.abs() <= 20).mean(),
        dentro_40ms=lambda e: (e.abs() <= 40).mean(),
    ).round(2)
    summary.to_csv(pilot / "boundary_summary.csv")
    (pilot / "boundary_skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=1))
    print(summary.to_string())
    print(f"palabras salteadas por fonemas fuera del vocabulario: {len(skipped)}")


if __name__ == "__main__":
    main(sys.argv[1])
