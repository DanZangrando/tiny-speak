"""Banco de imágenes auditivas (centroides) de un juez ya entrenado (utils/banks.py).

Reconstruye los datos del juez con su misma configuración (training.runner.judge_data) y escribe
en la carpeta del juez:
- centroids.pt: {"classes", "centroids" (C, D), "counts", "spread", "judge_checkpoint", "judge_sha256"};
- centroids.json: controles de calidad (centroide bien clasificado, separación, centroide más
  cercano en test) y procedencia. Se copia también a experiments/judges/... si la corrida es del lanzador.

Uso: .venv/bin/python scripts/build_centroids.py runs/judges/<cfg>/<lang>/s<seed> [--config configs/judges/<cfg>.json]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("judge_dir")
    ap.add_argument("--config", default=None, help="si falta, se toma de run.json")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-test-batches", type=int, default=None)
    ap.add_argument("--gate-only", action="store_true",
                    help="sólo aplicar la compuerta por centroides con el centroids.json que ya existe")
    args = ap.parse_args(argv)
    if args.gate_only:
        return gate_only(Path(args.judge_dir).resolve())

    import torch

    from training.audio_module import TinyEarsLightning
    from training.runner import judge_data, run_provenance
    from utils.banks import centroids_from, embed_loader, quality
    from utils.provenance import sha256_file

    jd = Path(args.judge_dir).resolve()
    run = json.loads((jd / "run.json").read_text()) if (jd / "run.json").exists() else {}
    cfg = json.loads(Path(args.config).read_text()) if args.config else run["config"]
    lang = args.lang or run["lang"]
    seed = args.seed if args.seed is not None else run.get("seed", 0)
    judge = cfg["judge"]
    config = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "judge"}
    prov = run_provenance()

    classes, loaders, summary, _ = judge_data(lang, judge, config, seed)
    ckpt = jd / "best_model.ckpt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyEarsLightning.load_from_checkpoint(str(ckpt), class_names=classes, map_location=dev)
    if model.model.classifier.out_features != len(classes):
        raise SystemExit(f"el juez tiene {model.model.classifier.out_features} clases y los datos {len(classes)}")
    model.freeze()
    print(f"[{lang} {judge}] imágenes auditivas de train ({summary['n']['train']} ejemplos)", flush=True)
    embs, labels = embed_loader(model, loaders["train"])
    mu, counts, spread = centroids_from(embs, labels, len(classes))
    print(f"[{lang} {judge}] test", flush=True)
    t_embs, t_labels = embed_loader(model, loaders["test"], args.max_test_batches)
    q = quality(model, mu, spread, classes, t_embs, t_labels)
    sha = sha256_file(ckpt)
    clf = model.model.classifier
    torch.save({"classes": classes, "centroids": mu, "counts": counts, "spread": spread,
                "classifier_weight": clf.weight.detach().cpu(), "classifier_bias": clf.bias.detach().cpu(),
                "judge_checkpoint": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
                "judge_sha256": sha, "language": lang, "judge": judge}, jd / "centroids.pt")
    rep = {"language": lang, "judge": judge, "seed": seed, "judge_sha256": sha, "n_train_examples": int(labels.numel()),
           "min_examples_per_class": int(counts.min()), **q, "provenance": prov, "script": "scripts/build_centroids.py",
           "created": datetime.now().isoformat(timespec="seconds")}
    (jd / "centroids.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    from training.judge_gate import GATE_FILE, apply_centroid_gate

    if (jd / GATE_FILE).exists():  # compuerta por centroides (decisión del 2026-12-04)
        gate = apply_centroid_gate(json.loads((jd / GATE_FILE).read_text()), rep)
        (jd / GATE_FILE).write_text(json.dumps(gate, ensure_ascii=False, indent=1))
        print(f"compuerta por centroides: {'pasa' if gate['passed'] else 'no pasa'} {gate['reasons']}")
    from workspace import records_root, runs_root

    jroot = runs_root() / "judges"
    rec = records_root() / "judges" / jd.relative_to(jroot) if jd.is_relative_to(jroot) else None
    if rec is not None:
        rec.mkdir(parents=True, exist_ok=True)
        for f in ("centroids.json", "judge_gate.json"):
            if (jd / f).exists():
                shutil.copy2(jd / f, rec / f)
    print(json.dumps({k: rep[k] for k in ("centroid_self_accuracy", "separation_ratio", "nearest_centroid_test_accuracy",
                                          "classifier_test_accuracy", "min_examples_per_class")}, indent=1))


def gate_only(jd: Path) -> None:
    from training.judge_gate import GATE_FILE, apply_centroid_gate

    gate = apply_centroid_gate(json.loads((jd / GATE_FILE).read_text()), json.loads((jd / "centroids.json").read_text()))
    (jd / GATE_FILE).write_text(json.dumps(gate, ensure_ascii=False, indent=1))
    from workspace import records_root, runs_root

    if jd.is_relative_to(runs_root() / "judges"):
        rec = records_root() / "judges" / jd.relative_to(runs_root() / "judges")
        rec.mkdir(parents=True, exist_ok=True)
        shutil.copy2(jd / GATE_FILE, rec / GATE_FILE)
    print(f"{jd.relative_to(ROOT)}: {'pasa' if gate['passed'] else 'no pasa'} "
          f"({gate['metric']} = {gate['value']:.4f}, umbral {gate['threshold']}) {gate['reasons']}")


if __name__ == "__main__":
    main()
