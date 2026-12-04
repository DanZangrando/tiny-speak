"""Corta en fonemas los clips de MSWC con alineación forzada, para el juez de fonemas (F3).

Los clips de MSWC (scripts/fetch_mswc.py) sólo traen límites de palabra. Acá cada clip de una
palabra del vocabulario se alinea contra su transcripción (la de F1, data/lexicon/<lang>/vocab.tsv)
con wav2vec2-xlsr-53-espeak-cv-ft y `torchaudio.functional.forced_align` (utils/alignment_check,
el mismo alineador que valida los límites de Piper: resolución 20 ms, piso de 27 ms de error
absoluto mediano).

Límites de cada fonema: empieza en el primer cuadro de su primer token y termina donde empieza
el siguiente fonema. El último termina en el último cuadro de su token más ``--tail-ms`` (la CTC
marca sólo un pico corto), sin pasarse del clip.

Filtro por clip (un clip que no pasa no da ningún corte):
- ``per``: distancia de edición entre lo que el alineador reconoce sin restricción (decodificación
  greedy) y la transcripción, sobre la cantidad de fonemas. Detecta clips con otra palabra, cortados
  o con un pedazo de la siguiente. Se descarta si ``per > --max-per``.
- ``score``: probabilidad media de los tokens alineados. Se descarta si ``score < --min-score``.
Los umbrales salen del piloto (``--limit``), y quedan en el reporte.

No se escriben wavs: cada fila del índice apunta al wav del clip (``file`` relativo,
``../mswc_words/...``) con ``start_ms``/``end_ms``; training/piper_dataset recorta al cargar.
Salida: data/audios/<lang>/mswc_phonemes/index.tsv (columnas de utils/audio_store) y
report_<run_id>.json. Sólo se cortan las palabras de ``--splits`` (por defecto train, como Piper).

Uso: .venv/bin/python scripts/align_mswc_phonemes.py --lang es [--limit 500] [--max-per 0.34 --min-score 0.5]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.audio_store import COLUMNS, new_run_id, phoneme_unit_id, read_index  # noqa: E402
from utils.provenance import git_info  # noqa: E402

SR = 16000
FRAME_S = 0.02
# Fonemas de F1 que el vocabulario del alineador no tiene: se alinean con un token cercano
# (la etiqueta del corte sigue siendo la de F1).
ALIGN_ALIAS = {"ɝ": "ɜː"}


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def phone_spans(groups, spans, n_frames: int, tail_frames: int):
    """[(inicio, fin)] en cuadros por fonema, a partir de los tramos de tokens de forced_align."""
    starts, k = [], 0
    for g in groups:
        starts.append(spans[k].start)
        k += len(g)
    last_end = spans[-1].end
    ends = starts[1:] + [min(n_frames, last_end + tail_frames)]
    return list(zip(starts, ends))


class Aligner:
    """wav2vec2 por lotes: devuelve, por clip, los tramos de cada fonema, el score y el PER."""

    def __init__(self, device=None):
        from utils.alignment_check import Wav2Vec2Aligner

        self.w = Wav2Vec2Aligner(device=device)
        self.inv = {v: k for k, v in self.w.vocab.items()}

    def tokens(self, phonemes):
        from utils.alignment_check import to_tokens

        return [to_tokens(ALIGN_ALIAS.get(p, p), self.w.vocab) for p in phonemes]

    def __call__(self, audios, phoneme_lists, tail_ms: float):
        import torch
        import torchaudio.functional as AF

        w = self.w
        inputs = w.feat([a for a in audios], sampling_rate=SR, return_tensors="pt", padding=True,
                        return_attention_mask=True)
        x = inputs.input_values.to(w.device)
        mask = inputs.attention_mask.to(w.device)
        with torch.inference_mode():
            lp = torch.log_softmax(w.model(x, attention_mask=mask).logits.float(), dim=-1)
        n_fr = w.model._get_feat_extract_output_lengths(mask.sum(-1)).tolist()
        out = []
        for i, phs in enumerate(phoneme_lists):
            groups = self.tokens(phs)
            if any(not g for g in groups):
                out.append({"fail": "sin_token"})
                continue
            T = int(n_fr[i])
            lpi = lp[i: i + 1, :T]
            tgt = [t for g in groups for t in g]
            if len(tgt) > T:
                out.append({"fail": "muy_corto"})
                continue
            greedy = [int(t) for t in torch.unique_consecutive(lpi[0].argmax(-1)) if int(t) != w.blank]
            labels, scores = AF.forced_align(lpi, torch.tensor([tgt], dtype=torch.int32, device=w.device), blank=w.blank)
            spans = AF.merge_tokens(labels[0], scores[0].exp(), blank=w.blank)
            ph = phone_spans(groups, spans, T, int(round(tail_ms / 1000 / FRAME_S)))
            out.append({"spans": ph, "score": float(np.mean([s.score for s in spans])),
                        "per": edit_distance(greedy, tgt) / len(tgt),
                        "greedy": "".join(self.inv.get(t, "?") for t in greedy)})
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=["es", "fr", "en"])
    ap.add_argument("--splits", default="train", help="particiones del vocabulario cuyas palabras se cortan")
    ap.add_argument("--max-per", type=float, default=None, help="descartar clips con PER mayor (None = no filtrar)")
    ap.add_argument("--min-score", type=float, default=None, help="descartar clips con score menor")
    ap.add_argument("--tail-ms", type=float, default=80.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="sólo N clips al azar (piloto): no escribe el índice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    lang = args.lang
    import soundfile as sf

    root = ROOT / "data" / "audios" / lang
    with (ROOT / "data" / "lexicon" / lang / "vocab.tsv").open(encoding="utf-8", newline="") as fh:
        vocab = {r["word_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
    units_path = ROOT / "data" / "lexicon" / lang / "units.json"
    units = None
    if units_path.exists():
        u = json.loads(units_path.read_text(encoding="utf8")).get("phonemes")
        units = {x["ipa"]: x["id"] for x in u} if isinstance(u, list) else u
    splits = set(args.splits.split(","))
    clips = [r for r in read_index(ROOT / "data" / "audios", lang, "mswc_words") if vocab[r["unit_id"]]["split"] in splits]
    if args.limit:
        rng = np.random.default_rng(args.seed)
        clips = [clips[i] for i in sorted(rng.choice(len(clips), size=min(args.limit, len(clips)), replace=False))]
    clips.sort(key=lambda r: float(r["dur_ms"]))  # lotes de largo parecido
    print(f"[{lang}] {len(clips)} clips de {len({c['unit_id'] for c in clips})} palabras ({args.splits})", flush=True)

    al = Aligner(args.device)
    run_id = new_run_id()
    rows, clip_stats, stats = [], [], Counter()
    t0 = time.time()
    for b in range(0, len(clips), args.batch):
        batch = clips[b: b + args.batch]
        audios = [sf.read(root / "mswc_words" / c["file"], dtype="float32")[0] for c in batch]
        phl = [vocab[c["unit_id"]]["phonemes"].split() for c in batch]
        for c, phs, res in zip(batch, phl, al(audios, phl, args.tail_ms)):
            if "fail" in res:
                stats[res["fail"]] += 1
                continue
            clip_stats.append({"sample_id": c["sample_id"], "word": vocab[c["unit_id"]]["word"], "phonemes": " ".join(phs),
                               "greedy": res["greedy"], "per": round(res["per"], 3), "score": round(res["score"], 3),
                               "voice_role": c["voice_role"]})
            if (args.max_per is not None and res["per"] > args.max_per) or \
               (args.min_score is not None and res["score"] < args.min_score):
                stats["filtrado"] += 1
                continue
            stats["clips_ok"] += 1
            for pos, (ph, (s, e)) in enumerate(zip(phs, res["spans"])):
                uid = phoneme_unit_id(ph, units)
                rows.append({"sample_id": f"{uid}/{c['sample_id'].replace('/', '__')}__{pos:02d}", "unit_id": uid,
                             "label": ph, "voice": "mswc", "speaker": c["speaker"], "voice_id": c["voice_id"],
                             "split": vocab[c["unit_id"]]["split"], "voice_role": c["voice_role"],
                             "params": json.dumps({"word_id": c["unit_id"], "pos": pos, "score": round(res["score"], 3),
                                                   "per": round(res["per"], 3)}, sort_keys=True, ensure_ascii=False),
                             "start_ms": f"{s * FRAME_S * 1000:.2f}", "end_ms": f"{e * FRAME_S * 1000:.2f}",
                             "source_sample": c["sample_id"], "sr": str(SR), "dur_ms": f"{(e - s) * FRAME_S * 1000:.2f}",
                             "file": "../mswc_words/" + c["file"], "run_id": run_id})
        if (b // args.batch) % 50 == 0:
            print(f"  {b + len(batch)}/{len(clips)} ({time.time() - t0:.0f} s)", flush=True)

    pers = np.array([c["per"] for c in clip_stats])
    scores = np.array([c["score"] for c in clip_stats])
    q = lambda a: {f"p{p}": round(float(np.percentile(a, p)), 3) for p in (10, 25, 50, 75, 90)} if a.size else {}  # noqa: E731
    g = git_info(ROOT)
    report = {"lang": lang, "run_id": run_id, "created": datetime.now().isoformat(timespec="seconds"),
              "commit": g["commit"], "dirty": g["dirty"], "script": "scripts/align_mswc_phonemes.py", "argv": sys.argv[1:],
              "aligner": {"model": al.w.model_name, "revision": al.w.revision, "alias": ALIGN_ALIAS},
              "splits": sorted(splits), "max_per": args.max_per, "min_score": args.min_score, "tail_ms": args.tail_ms,
              "n_clips": len(clips), "stats": dict(stats), "per": q(pers), "score": q(scores),
              "n_cuts": len(rows), "cuts_by_label": dict(Counter(r["label"] for r in rows).most_common()),
              "seconds": round(time.time() - t0)}
    out_dir = root / "mswc_phonemes"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.limit:
        report["clips"] = clip_stats
        (out_dir / f"pilot_{run_id}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(json.dumps({k: report[k] for k in ("stats", "per", "score", "n_cuts", "seconds")}, ensure_ascii=False))
        print(f"-> {out_dir / f'pilot_{run_id}.json'}")
        return
    with (out_dir / "index.tsv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["sample_id"]):
            w.writerow(r)
    (out_dir / f"report_{run_id}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps({k: report[k] for k in ("stats", "per", "score", "n_cuts", "seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
