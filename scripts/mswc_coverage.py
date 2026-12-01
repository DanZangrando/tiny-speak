"""Cobertura del Multilingual Spoken Words Corpus (MSWC) para los jueces, sin bajar audio.

Lee los metadatos de MSWC (data/reference/mswc/<lang>/{train,dev,test}.csv: LINK, WORD, VALID,
SPEAKER, GENDER; https://huggingface.co/datasets/MLCommons/ml_spoken_words, CC BY 4.0) y mide,
por idioma:
- cuántas de las palabras del vocabulario (data/lexicon/<lang>/vocab.tsv) y del pool tienen
  grabaciones válidas, de cuántos hablantes distintos y con qué reparto de género;
- cuántas palabras llegan a K hablantes distintos (K = 5, 10, 20, 50);
- cuántos hablantes hay y cuántas palabras del vocabulario graba cada uno (para separar
  hablantes de train y de test sin perder palabras);
- qué fracción de los clips del idioma son del vocabulario (estima cuánto audio hace falta).

Escribe experiments/mswc/coverage.json. Uso: .venv/bin/python scripts/mswc_coverage.py
"""
from __future__ import annotations

import csv
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.provenance import git_info  # noqa: E402

MSWC = ROOT / "data" / "reference" / "mswc"
LEX = ROOT / "data" / "lexicon"
OUT = ROOT / "experiments" / "mswc" / "coverage.json"
KS = (5, 10, 20, 50)
# Tamaño del audio opus de MSWC por idioma (API de Hugging Face, 2026-12-01)
AUDIO_GB = {"es": 7.39, "fr": 13.42, "en": 34.96}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip().lower())


def read_words(path: Path, col: str, ok_col: str | None = None) -> list[str]:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return [nfc(r[col]) for r in rows if ok_col is None or r.get(ok_col) == "ok"]


def load_mswc(lang: str):
    """{palabra: [(hablante, género, split_mswc)]} sólo de los clips válidos; y el total de clips."""
    by_word = defaultdict(list)
    total = 0
    for split in ("train", "dev", "test"):
        with (MSWC / lang / f"{split}.csv").open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                total += 1
                if r["VALID"] != "True" or r["SPEAKER"] in ("", "NA"):
                    continue
                by_word[nfc(r["WORD"])].append((r["SPEAKER"], r["GENDER"], split))
    return by_word, total


def word_stats(words: list[str], by_word: dict) -> dict:
    found = [w for w in words if w in by_word]
    n_spk = {w: len({s for s, _, _ in by_word[w]}) for w in found}
    clips = sum(len(by_word[w]) for w in found)
    spk_gender = {}
    for w in found:
        for s, g, _ in by_word[w]:
            spk_gender[s] = g
    words_per_spk = Counter(s for w in found for s in {s for s, _, _ in by_word[w]})
    med = sorted(n_spk.values())[len(n_spk) // 2] if n_spk else 0
    return {
        "n_words": len(words), "n_found": len(found), "pct_found": round(100 * len(found) / max(1, len(words)), 1),
        "clips": clips, "speakers": len(spk_gender),
        "speakers_by_gender": dict(Counter(spk_gender.values())),
        "words_with_ge_k_speakers": {k: sum(v >= k for v in n_spk.values()) for k in KS},
        "speakers_per_word_median": med,
        "speakers_with_ge_k_words": {k: sum(v >= k for v in words_per_spk.values()) for k in (10, 50, 100, 300)},
        "missing_examples": [w for w in words if w not in by_word][:30],
    }


def main():
    g = git_info(ROOT)
    out = {"created": datetime.now().isoformat(timespec="seconds"), "commit": g["commit"], "dirty": g["dirty"],
           "source": "MSWC 1.0 (MLCommons/ml_spoken_words, CC BY 4.0), metadatos train/dev/test",
           "valid_only": True, "langs": {}}
    for lang in ("es", "fr", "en"):
        by_word, total = load_mswc(lang)
        vocab = read_words(LEX / lang / "vocab.tsv", "word")
        with (LEX / lang / "vocab.tsv").open(encoding="utf-8", newline="") as fh:
            splits = {nfc(r["word"]): r["split"] for r in csv.DictReader(fh, delimiter="\t")}
        pool = read_words(LEX / lang / "pool.tsv", "word", ok_col="status")
        st = {"mswc_clips_total": total, "mswc_words_total": len(by_word),
              "vocab": word_stats(vocab, by_word),
              "vocab_by_split": {s: word_stats([w for w in vocab if splits[w] == s], by_word) for s in ("train", "val", "test")},
              "pool": word_stats(pool, by_word)}
        frac = st["vocab"]["clips"] / max(1, total)
        st["vocab_clip_fraction"] = round(frac, 4)
        st["audio_gb_total"] = AUDIO_GB[lang]
        st["audio_gb_vocab_estimate"] = round(AUDIO_GB[lang] * frac, 2)
        out["langs"][lang] = st
        v = st["vocab"]
        print(f"[{lang}] vocabulario: {v['n_found']}/{v['n_words']} ({v['pct_found']} %), {v['clips']} clips, "
              f"{v['speakers']} hablantes {v['speakers_by_gender']}, mediana {v['speakers_per_word_median']} hablantes "
              f"por palabra, con ≥ K hablantes {v['words_with_ge_k_speakers']}; pool {st['pool']['n_found']}/"
              f"{st['pool']['n_words']}; audio del vocabulario ≈ {st['audio_gb_vocab_estimate']} GB de {AUDIO_GB[lang]}",
              flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
