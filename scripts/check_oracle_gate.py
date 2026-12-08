"""Compuerta funcional (decisión del 2026-12-04): el oráculo de TinyReader tiene que leer bien y parejo.

Con los fonemas reales de cada palabra (condición oráculo) no hay ortografía: si los jueces
fueran peores en un idioma, el oráculo lo mostraría. Pasa si, promediando las semillas, la
exactitud en las 200 palabras de test (judge_acc) es ≥ MIN_ACC en cada idioma y la diferencia
entre el mejor y el peor idioma es ≤ MAX_SPREAD. Umbrales fijados antes de las corridas definitivas.

Uso: .venv/bin/python scripts/check_oracle_gate.py [--config oraculo]
Escribe experiments/reader/<config>/oracle_gate.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MIN_ACC, MAX_SPREAD = 0.85, 0.05


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="oraculo")
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    args = ap.parse_args(argv)
    from workspace import records_root

    base = records_root() / "reader" / args.config
    per = {}
    for lang in args.langs:
        accs = [json.loads(p.read_text())["test"]["judge_acc"] for p in sorted((base / lang).glob("s*/test_report.json"))]
        if not accs:
            raise SystemExit(f"no hay corridas de {args.config} en {lang}")
        per[lang] = {"n_seeds": len(accs), "mean": statistics.mean(accs),
                     "sd": statistics.stdev(accs) if len(accs) > 1 else None, "values": accs}
    means = [v["mean"] for v in per.values()]
    reasons = [f"{l}: {v['mean']:.3f} < {MIN_ACC}" for l, v in per.items() if v["mean"] < MIN_ACC]
    spread = max(means) - min(means)
    if spread > MAX_SPREAD:
        reasons.append(f"diferencia entre idiomas {spread:.3f} > {MAX_SPREAD}")
    out = {"passed": not reasons, "min_acc": MIN_ACC, "max_spread": MAX_SPREAD, "spread": spread, "per_lang": per,
           "reasons": reasons, "created": datetime.now().isoformat(timespec="seconds"),
           "script": "scripts/check_oracle_gate.py"}
    (base / "oracle_gate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("passed", "spread", "reasons")}, ensure_ascii=False),
          {l: round(v["mean"], 4) for l, v in per.items()})
    from workspace import smoke

    # En el experimento, una compuerta no pasada detiene la corrida. En una prueba (épocas reducidas)
    # se registra y se sigue: sólo se comprueba que la cadena corre.
    return 0 if out["passed"] or smoke() else 1


if __name__ == "__main__":
    sys.exit(main())
