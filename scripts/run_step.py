"""Lanzador versionado de los pasos 2 (TinyEyes) y 3 (TinyReader).

Uso:
  .venv/bin/python scripts/run_step.py eyes rule --langs es fr en --seeds 0
  .venv/bin/python scripts/run_step.py reader lectura oraculo --langs es fr en --seeds 0 1 2 3 4

Cada corrida: runs/<paso>/<config>/<lang>/s<seed>/ (checkpoint, imagined.pt, logs) y copia citable
en experiments/<paso>/<config>/<lang>/s<seed>/ (test_report.json, history.jsonl, run.json). Las rutas
de los jueces y de TinyEyes salen de la configuración (configs/<paso>/<config>.json, con {lang}).
Se niega a correr con el árbol modificado salvo --allow-dirty (entonces guarda git_diff.patch).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.runs import load_config, publish, require_clean, run_dirs  # noqa: E402

COPY = ("test_report.json", "history.jsonl", "run.json", "git_diff.patch")


def resolve(cfg: dict) -> dict:
    """Rutas relativas de la configuración → absolutas desde la carpeta activa ({lang} queda).

    En exploración es la raíz del repo; en un experimento, corridas/<EXP-NNN>/ (workspace.py).
    """
    from workspace import resolve as ws_resolve

    out = dict(cfg)
    for k in ("phoneme_judge", "word_judge", "eyes"):
        if k in out and not Path(out[k]).is_absolute():
            out[k] = str(ws_resolve(out[k]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["eyes", "reader"])
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    require_clean(args.allow_dirty)
    if args.step == "eyes":
        from training.step2_eyes import train_eyes as train
    else:
        from training.step3_reader import train_reader as train
    for name in args.configs:
        cfg = load_config(args.step, name)
        config = resolve({k: v for k, v in cfg.items() if not k.startswith("_")})
        for lang in args.langs:
            for seed in args.seeds:
                out, rec = run_dirs(args.step, name, lang, f"s{seed}", overwrite=args.overwrite)
                t0 = time.time()
                rep = train(lang, config, out, seed, out / "history.jsonl")
                run = {"step": args.step, "name": name, "lang": lang, "seed": seed,
                       "config_file": f"configs/{args.step}/{name}.json", "config": cfg, "argv": sys.argv[1:],
                       "seconds": round(time.time() - t0), "finished": datetime.now().isoformat(timespec="seconds"),
                       "provenance": rep.get("provenance")}
                (out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1))
                publish(out, rec, COPY)
                key = {"eyes": lambda r: {s: round(r[s]["letter_accuracy"], 4) for s in ("val", "test")},
                       "reader": lambda r: {s: {k: round(v, 4) for k, v in r[s].items() if k != "per_word"}
                                            for s in ("val", "test")}}[args.step]
                print("DONE", json.dumps({"step": args.step, "name": name, "lang": lang, "seed": seed,
                                          **key(rep), "seconds": run["seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
