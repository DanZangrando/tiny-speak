"""Lanzador versionado de los jueces (paso 1): una corrida por configuración, idioma y semilla.

Reemplaza a los scripts de corrida que vivían fuera del repo (auditoría 2026-12-04). Cada corrida:
- lee su configuración de configs/judges/<nombre>.json (versionada);
- se niega a correr con el árbol de git modificado salvo ``--allow-dirty`` (y entonces guarda el diff);
- escribe checkpoint, historial y logs en runs/judges/<nombre>/<lang>/s<seed>/ (no versionado);
- copia lo que hace falta para citar la corrida (test_report.json, judge_gate.json, history.jsonl,
  run.json) a experiments/judges/<nombre>/<lang>/s<seed>/ (versionado);
- no pisa una corrida existente salvo ``--overwrite``.

Uso: .venv/bin/python scripts/run_judge.py words_mswc_eq --langs es fr en --seeds 0
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COPY = ("test_report.json", "judge_gate.json", "history.jsonl", "run.json", "git_diff.patch")


def run_one(name: str, cfg: dict, lang: str, seed: int, overwrite: bool) -> dict:
    from training.runner import train_judge

    from workspace import records_root, runs_root

    out = runs_root() / "judges" / name / lang / f"s{seed}"
    rec = records_root() / "judges" / name / lang / f"s{seed}"
    if (out / "test_report.json").exists() and not overwrite:
        raise SystemExit(f"ya existe {out}; usar --overwrite para repetirla")
    if out.exists():
        shutil.rmtree(out)  # sólo con --overwrite: la carpeta es de esta misma corrida
    out.mkdir(parents=True)
    config = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "judge"}
    t0 = time.time()
    ckpt, _ = train_judge(lang, cfg["judge"], config, output_dir=str(out), seed=seed,
                          history_path=str(out / "history.jsonl"),
                          progress_callback=lambda f, m: print(f"  [{lang} s{seed}] {f:.2f} {m}", flush=True))
    report = json.loads((out / "test_report.json").read_text())
    run = {"name": name, "lang": lang, "seed": seed, "judge": cfg["judge"], "config_file": f"configs/judges/{name}.json",
           "config": cfg, "argv": sys.argv[1:], "checkpoint": str(Path(ckpt).relative_to(ROOT)),
           "seconds": round(time.time() - t0), "finished": datetime.now().isoformat(timespec="seconds"),
           "provenance": report.get("provenance")}
    (out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1))
    rec.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        if (out / f).exists():
            shutil.copy2(out / f, rec / f)
    return {"lang": lang, "seed": seed, "kappa": round(report["kappa"], 4), "accuracy": round(report["accuracy"], 4),
            "balanced_accuracy": round(report["balanced_accuracy"], 4),
            "per_source": {s: round(v["accuracy"], 4) for s, v in report["per_source"].items()},
            "passed": report["gate"]["passed"], "seconds": run["seconds"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="nombre de configs/judges/<nombre>.json")
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--allow-dirty", action="store_true", help="correr con cambios sin commitear (se guarda el diff)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    from utils.provenance import git_info

    if git_info(ROOT)["dirty"] and not args.allow_dirty:
        raise SystemExit("el árbol de git tiene cambios: commitear antes de correr, o --allow-dirty")
    cfg = json.loads((ROOT / "configs" / "judges" / f"{args.config}.json").read_text())
    for lang in args.langs:
        for seed in args.seeds:
            print("DONE", json.dumps(run_one(args.config, cfg, lang, seed, args.overwrite)), flush=True)


if __name__ == "__main__":
    main()
