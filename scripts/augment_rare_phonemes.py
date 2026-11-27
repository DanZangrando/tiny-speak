"""Refuerzo de las clases de fonema con pocos ejemplos, sólo para el juez de fonemas.

Para cada idioma: los fonemas del vocabulario con menos de --min-tokens apariciones en palabras
de entrenamiento se completan con palabras del pool que NO están en el vocabulario (las más
frecuentes primero, utils/vocab_builder.select_pool_extra). Esas palabras se sintetizan con las
mismas voces y variaciones que F2 y se cortan sólo en los fonemas reforzados. El lector nunca las
ve: no tocan la partición del vocabulario.

Escribe:
  data/lexicon/<lang>/pool_extra.tsv   word_id (x_NNNN), word, phonemes, …, split=pool_extra, targets
  data/lexicon/<lang>/pool_extra.json  antes, agregados y después por fonema; los que no llegan
  data/audios/<lang>/pool_words/       audio de esas palabras
  data/audios/<lang>/phonemes_pool/    sus cortes de los fonemas reforzados

Uso: .venv/bin/python scripts/augment_rare_phonemes.py [--langs es fr en] [--min-tokens 20] [--no-audio]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.provenance import git_info  # noqa: E402
from utils.vocab_builder import select_pool_extra  # noqa: E402

# Palabras del pool que el filtro de formas de F1 dejó pasar y no sirven de ejemplo: nombres
# propios y palabras de otro idioma leídas con reglas francesas. Lista revisable.
EXCLUDE = {
    "fr": {"und", "brunswick", "hunter", "duncan", "verdun"},
}

COLS = ["word_id", "word", "phonemes", "n_letters", "n_phonemes", "zipf", "split", "targets"]


def read_tsv(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    ap.add_argument("--min-tokens", type=int, default=20)
    ap.add_argument("--no-audio", action="store_true", help="sólo elegir las palabras")
    args = ap.parse_args(argv)
    g = git_info(ROOT)
    for lang in args.langs:
        lex = ROOT / "data" / "lexicon" / lang
        pool = [r for r in read_tsv(lex / "pool.tsv") if r["word"] not in EXCLUDE.get(lang, set())]
        sel = select_pool_extra(read_tsv(lex / "vocab.tsv"), pool, args.min_tokens)
        rows = []
        for i, (r, targets) in enumerate(sel["words"], 1):
            rows.append({"word_id": f"x_{i:04d}", "word": r["word"], "phonemes": r["phonemes"], "n_letters": r["n_letters"],
                         "n_phonemes": r["n_phonemes"], "zipf": r["zipf"], "split": "pool_extra", "targets": ",".join(targets)})
        with open(lex / "pool_extra.tsv", "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        summary = {"lang": lang, "created": datetime.now().isoformat(timespec="seconds"), "commit": g["commit"],
                   "dirty": g["dirty"], "script": "scripts/augment_rare_phonemes.py", "min_tokens": args.min_tokens,
                   "criterio": "palabras del pool fuera del vocabulario, por Zipf descendente, hasta que cada fonema "
                               "llegue a min_tokens apariciones en palabras de entrenamiento",
                   "uso": "sólo el juez de fonemas (TinyEars-fonemas); el lector no ve estas palabras",
                   "excluidas": sorted(EXCLUDE.get(lang, set())), "n_words": len(rows), "antes": sel["before"], "agregados": sel["added"], "despues": sel["after"],
                   "no_llegan": sel["short"]}
        (lex / "pool_extra.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf8")
        print(f"[{lang}] {len(rows)} palabras del pool; antes {sel['before']} → después {sel['after']}"
              f"{'; no llegan: ' + ', '.join(sel['short']) if sel['short'] else ''}", flush=True)
        if args.no_audio or not rows:
            continue
        import generate_audio_piper

        generate_audio_piper.main(["--lang", lang, "--vocab", str(lex / "pool_extra.tsv"), "--kinds", "words",
                                   "--words-kind", "pool_words", "--phonemes-kind", "phonemes_pool",
                                   "--cut-splits", "pool_extra", "--cut-labels", ",".join(sel["before"]),
                                   "--clear", "--validate-n", "0"])


if __name__ == "__main__":
    main()
