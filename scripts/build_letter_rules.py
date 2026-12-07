"""Reglas por letra del paso 2 (TinyEyes), distancia de reparación y techo de recuperabilidad.

1. Vuelve a ajustar la alineación EM letra → fonemas SIN las palabras de val y test (pool + train),
   para que nada de lo que TinyReader lee en test influya en las reglas (auditoría 2026-12-04). La
   alineación original de data/lexicon/<lang>/align.tsv se ajustó con todo el pool (PREREGISTRO §1):
   se informa en qué letras cambia la regla.
2. Reglas con las alineaciones de las 800 palabras de train (utils/letter_rules.fit_rules).
3. Por palabra del vocabulario: lectura por regla, distancia de reparación y colisiones.

Salida: data/lexicon/<lang>/letter_rules.json (versionado) y un resumen en
experiments/letter_rules/summary.json.

Uso: .venv/bin/python scripts/build_letter_rules.py [--langs es fr en] [--eps-threshold 0.5]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.g2p_align import align, parse_alignment  # noqa: E402
from utils.letter_rules import add_context, fit_context_rules, fit_rules, summarize, summarize_context, word_table  # noqa: E402
from utils.provenance import git_info, sha256_file  # noqa: E402

ALIGN_PARAMS = {"max_g": 1, "max_p": 2, "allow_eps": True, "n_iter": 50, "n_restarts": 5, "seed": 0}


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def build(lang: str, eps_threshold: float, g: dict) -> dict:
    lex = ROOT / "data" / "lexicon" / lang
    arows = read_tsv(lex / "align.tsv")
    vocab = read_tsv(lex / "vocab.tsv")
    units = json.loads((lex / "units.json").read_text(encoding="utf8"))
    letters = [x["letter"] for x in units["letters"]]

    fit_rows = [r for r in arows if r["split"] not in ("val", "test")]
    t0 = time.time()
    res = align([r["word"] for r in fit_rows], [r["phonemes"].split() for r in fit_rows], **ALIGN_PARAMS)
    em_s = round(time.time() - t0, 1)
    new_al = {r["word"]: a for r, a in zip(fit_rows, res.alignments)}
    train_words = [r["word"] for r in arows if r["split"] == "train"]
    missing = [w for w in train_words if new_al.get(w) is None]
    if missing:
        raise RuntimeError(f"[{lang}] {len(missing)} palabras de train sin alineación: {missing[:5]}")
    vocab_words = {v["word"] for v in vocab}
    pool_al = [a for r, a in zip(fit_rows, res.alignments) if r["word"] not in vocab_words and a is not None]
    rules = fit_rules([new_al[w] for w in train_words], letters, eps_threshold, pool_al)

    old_al = {r["word"]: parse_alignment(r["alignment"]) for r in arows if r["split"] == "train"}
    rules_old = fit_rules([old_al[w] for w in train_words], letters, eps_threshold,
                          [parse_alignment(r["alignment"]) for r in arows if r["word"] not in vocab_words and r["alignment"]])
    changed = {g: {"antes": rules_old[g]["phonemes"], "ahora": rules[g]["phonemes"]}
               for g in letters if rules_old[g]["phonemes"] != rules[g]["phonemes"]}
    n_changed_al = sum(new_al[w] != old_al[w] for w in train_words)

    entries = [(v["word_id"], v["word"], v["phonemes"].split(), v["split"]) for v in vocab]
    rows = word_table(entries, rules)
    ctx_rules = fit_context_rules([new_al[w] for w in train_words], eps_threshold)
    add_context(rows, ctx_rules, rules)
    return {
        "lang": lang, "created": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_letter_rules.py", "commit": g["commit"], "dirty": g["dirty"],
        "inputs": {p: sha256_file(lex / p) for p in ("align.tsv", "vocab.tsv", "units.json")},
        "params": {"eps_threshold": eps_threshold, "align": ALIGN_PARAMS,
                   "em_fit_words": len(fit_rows), "em_fit_splits": "pool + train (sin val ni test)",
                   "rules_from": "alineaciones de las palabras de train", "em_seconds": em_s},
        "em_refit_vs_original": {"train_alignments_changed": n_changed_al, "letters_rule_changed": changed},
        "rules": rules,
        "letters_without_rule": [g for g in letters if rules[g]["source"] == "sin_regla"],
        "summary": summarize(rows),
        "context_rules": {k: {"phonemes": r["phonemes"], "p": r["p"], "n": r["n"]} for k, r in sorted(ctx_rules.items())},
        "context_summary": summarize_context(rows),
        "words": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    ap.add_argument("--eps-threshold", type=float, default=0.5)
    args = ap.parse_args(argv)
    g = git_info(ROOT)  # antes de escribir nada: las salidas propias no cuentan como cambios
    summary = {}
    for lang in args.langs:
        out = build(lang, args.eps_threshold, g)
        (ROOT / "data" / "lexicon" / lang / "letter_rules.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
        summary[lang] = {k: out[k] for k in ("created", "commit", "dirty", "inputs", "params", "em_refit_vs_original",
                                             "letters_without_rule", "summary", "context_summary")}
        summary[lang]["rules"] = {g: {"phonemes": r["phonemes"], "p": r["p"], "p_silence": r["p_silence"],
                                      "source": r["source"]} for g, r in out["rules"].items()}
        s = out["summary"]
        print(f"[{lang}] reglas cambiadas por el reajuste: {out['em_refit_vs_original']['letters_rule_changed']}")
        print(f"[{lang}] mudas: {[g for g, r in out['rules'].items() if r['phonemes'] == []]}; "
              f"dos fonemas: {[g for g, r in out['rules'].items() if r['phonemes'] and len(r['phonemes']) > 1]}; "
              f"sin regla: {out['letters_without_rule']}")
        for sp in ("train", "test", "all"):
            print(f"   {sp}: {s[sp]}")
        print(f"   contexto: {out['context_summary']}")
    d = ROOT / "experiments" / "letter_rules"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
