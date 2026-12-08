"""Sonda de orden: ¿TinyReader entrenado usa el orden de los sonidos para llegar a la palabra?

Toma los TinyReader ya entrenados en orden normal (oráculo y lectura, todas las semillas) y los evalúa
en las 200 palabras de test con dos versiones de la misma serie: en orden y con las letras barajadas
(cada letra con sus fonemas; 5 series por palabra). Nada se reentrena. Si la exactitud no cae al
barajar, el modelo reconoce un conjunto de sonidos y no está uniendo en orden.

También calcula el techo por anagramas: la fracción de palabras de test cuyo multiconjunto de sonidos
(los de la serie de esa condición) coincide con el de otra palabra de test. Con el orden barajado,
esas palabras no se pueden distinguir; sin orden, el techo es 1 − esa fracción (contando una por grupo).

Salida: experiments/reader/order_probe/summary.json.
Uso: .venv/bin/python scripts/eval_order_probe.py [--langs es fr en] [--conds oraculo lectura]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def series_tokens(word: dict, cond: str, rules: dict):
    """Los sonidos de la serie de una palabra como multiconjunto (la lectura usa los de la regla)."""
    toks = []
    for g, chunk in word["alignment"]:
        phs = list(chunk) if cond == "oraculo" else list(rules[g]["phonemes"])
        toks += phs or ["sil"]
    return tuple(sorted(toks))


def anagram_ceiling(words, cond, rules) -> dict:
    groups = Counter(series_tokens(w, cond, rules) for w in words)
    shared = sum(n for n in groups.values() if n > 1)
    best = sum(1 for _ in groups) / len(words)  # una palabra acertada por multiconjunto
    return {"words_sharing_multiset": shared / len(words), "ceiling_without_order": best}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    ap.add_argument("--conds", nargs="+", default=["oraculo", "lectura"])
    ap.add_argument("--draws", type=int, default=5)
    args = ap.parse_args(argv)

    import torch

    from scripts.eval_independent_judge import reader_outputs
    from training.runner import run_provenance
    from training.step2_eyes import load_bank
    from training.step3_reader import vocab

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prov = run_provenance()
    from workspace import records_root, resolve, runs_root

    out_dir = records_root() / "reader" / "order_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"what": __doc__.split("\n")[0], "draws": args.draws, "provenance": prov,
               "finished": None, "languages": {}}
    for lang in args.langs:
        words, rules = vocab(lang)
        test = [w for w in words if w["split"] == "test"]
        res = {}
        for cond in args.conds:
            runs = sorted((runs_root() / "reader" / cond / lang).glob("s*"))
            per_seed = []
            for rd in runs:
                cfg = json.loads((rd / "run.json").read_text())["config"]
                wbank = load_bank(str(resolve(cfg["word_judge"].format(lang=lang))))
                W, b = wbank["classifier_weight"].float().to(dev), wbank["classifier_bias"].float().to(dev)
                accs = {}
                for name, shuffle in (("en_orden", False), ("barajado", True)):
                    y, lab, cand, seed = reader_outputs(rd, lang, dev, shuffle=shuffle, draws=args.draws)
                    cand = cand.to(dev)
                    pos = {int(c): k for k, c in enumerate(cand.tolist())}
                    local = torch.tensor([pos[int(l)] for l in lab], device=dev)
                    accs[name] = float(((y @ W[cand].T + b[cand]).argmax(1) == local).float().mean())
                per_seed.append({"seed": seed, **accs})
                print(lang, cond, rd.name, {k: round(v, 3) for k, v in accs.items()}, flush=True)
            agg = {k: {"mean": statistics.mean(r[k] for r in per_seed), "sd": statistics.stdev(r[k] for r in per_seed)}
                   for k in ("en_orden", "barajado")}
            res[cond] = {"per_seed": per_seed, **agg, "anagrams": anagram_ceiling(test, cond, rules)}
        summary["languages"][lang] = res
    summary["finished"] = datetime.now().isoformat(timespec="seconds")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
