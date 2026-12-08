"""Evaluación de TinyReader con un juez de palabras independiente (otra semilla, nunca usado en la pérdida).

TinyReader produce imágenes auditivas en el espacio del juez 1 (con el que se entrenó). El juez 2
(misma configuración, otra semilla) tiene su propio espacio interno, así que primero se aprende una
traducción lineal del espacio 1 al 2 (ridge, con término independiente) con pares de imágenes
auditivas del MISMO audio, sólo de palabras de train: las 200 palabras de test nunca intervienen.
Después, la salida de TinyReader para cada serie de test se traduce y el juez 2, restringido a las
200 palabras de test, elige una palabra.

Controles que se informan:
- fidelidad de la traducción: con audio de test (hablantes y voces no vistos) de las palabras de
  test, cuánto acierta el juez 2 sobre la imagen traducida del juez 1, frente a su propia imagen;
- el mismo cálculo para las tres condiciones (oráculo, regla, lectura) y el efecto lectura − oráculo.

Salida: experiments/reader/independent_judge/<lang>.json y summary.json.
Uso: .venv/bin/python scripts/eval_independent_judge.py [--langs es fr en] [--judge2-seed 1]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_judge(judge_dir: Path, classes, dev):
    from training.audio_module import TinyEarsLightning

    m = TinyEarsLightning.load_from_checkpoint(str(judge_dir / "best_model.ckpt"), class_names=classes, map_location=dev)
    m.freeze()
    return m


def paired_embeddings(j1, j2, loader, keep_labels, max_batches=None):
    import torch

    X1, X2, Y = [], [], []
    with torch.no_grad():
        for i, b in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            sel = [k for k, l in enumerate(b["label"].tolist()) if l in keep_labels]
            if not sel:
                continue
            wav = [b["waveforms"][k] for k in sel]
            vid = [b["metadata"][k]["voice_id"] for k in sel]
            X1.append(j1.embed(wav, vid).float().cpu())
            X2.append(j2.embed(wav, vid).float().cpu())
            Y.append(b["label"][sel])
    return torch.cat(X1), torch.cat(X2), torch.cat(Y)


def fit_ridge(X, Y, lam):
    import torch

    Xa = torch.cat([X, torch.ones(len(X), 1)], 1).double()
    A = Xa.T @ Xa + lam * torch.eye(Xa.size(1), dtype=torch.float64)
    return torch.linalg.solve(A, Xa.T @ Y.double()).float()


def apply_map(W, X):
    import torch

    return torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1) @ W.to(X.device)


def restricted_acc(clf, Z, labels, cand):
    import torch

    pos = {int(c): k for k, c in enumerate(cand.tolist())}
    local = torch.tensor([pos[int(l)] for l in labels], device=Z.device)
    logits = clf(Z)[:, cand.to(Z.device)]
    return float((logits.argmax(1) == local).float().mean())


def reader_outputs(run_dir: Path, lang: str, dev, shuffle: bool = False, draws: int | None = None):
    """Salidas de un TinyReader ya entrenado sobre sus series de test (las mismas que en su informe).

    ``shuffle`` baraja el orden de las letras de cada serie (sonda de orden, scripts/eval_order_probe.py).
    """
    import torch
    from torch.utils.data import DataLoader

    from models.tiny_reader import TinyReaderSynthesis
    from scripts.run_step import resolve
    from training.step2_eyes import load_bank
    from training.step3_reader import LetterSource, WordSeries, collate, vocab

    run = json.loads((run_dir / "run.json").read_text())
    cfg = resolve({k: v for k, v in run["config"].items() if not k.startswith("_")})
    seed = run["seed"]
    phon = load_bank(cfg["phoneme_judge"].format(lang=lang))
    wbank = load_bank(cfg["word_judge"].format(lang=lang))
    words, rules = vocab(lang)
    imagined = None
    if cfg["input"] == "lectura":
        imagined = torch.load(Path(cfg["eyes"].format(lang=lang)) / "imagined.pt", weights_only=False)
    src = LetterSource(cfg["input"], phon, rules, imagined, shuffle=shuffle)
    test = [w for w in words if w["split"] == "test"]
    lab = [wbank["index"][w["word_id"]] for w in test]
    if draws is None:
        draws = int(cfg.get("eval_draws", 5 if cfg["input"] == "lectura" else 1))
    loader = DataLoader(WordSeries(test, lab, src, "test", seed + 2, draws), batch_size=256, collate_fn=collate)
    state = torch.load(run_dir / "best_model.ckpt", map_location="cpu", weights_only=False)
    hp = state["hyper_parameters"]
    model = TinyReaderSynthesis(hp.get("in_dim", phon["centroids"].size(1)), wbank["centroids"].size(1),
                                hp.get("hidden_dim", 256), hp.get("num_layers", 2), hp.get("dropout", 0.1))
    model.load_state_dict({k[len("model."):]: v for k, v in state["state_dict"].items() if k.startswith("model.")})
    model.to(dev).eval()
    ys, ls = [], []
    with torch.no_grad():
        for x, lengths, l, _ in loader:
            ys.append(model(x.to(dev), lengths))
            ls.append(l)
    return torch.cat(ys), torch.cat(ls), torch.tensor(sorted(set(lab))), run["seed"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=["es", "fr", "en"])
    ap.add_argument("--judge-config", default="words_eq3")
    ap.add_argument("--judge2-seed", type=int, default=1)
    ap.add_argument("--conds", nargs="+", default=["oraculo", "regla", "lectura"])
    ap.add_argument("--ridge", type=float, default=1.0)
    args = ap.parse_args(argv)

    import torch

    from training.runner import judge_data, run_provenance
    from training.step3_reader import vocab

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prov = run_provenance()
    from workspace import records_root, runs_root

    out_dir = records_root() / "reader" / "independent_judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for lang in args.langs:
        j1_dir = runs_root() / "judges" / args.judge_config / lang / "s0"
        j2_dir = runs_root() / "judges" / args.judge_config / lang / f"s{args.judge2_seed}"
        jrun = json.loads((j1_dir / "run.json").read_text())
        jcfg = {k: v for k, v in jrun["config"].items() if not k.startswith("_") and k != "judge"}
        classes, loaders, _, _ = judge_data(lang, "words", jcfg, 0)
        j1, j2 = load_judge(j1_dir, classes, dev), load_judge(j2_dir, classes, dev)
        words, _ = vocab(lang)
        idx = {c: i for i, c in enumerate(classes)}
        train_lab = {idx[w["word_id"]] for w in words if w["split"] == "train"}
        test_lab = {idx[w["word_id"]] for w in words if w["split"] == "test"}
        print(f"[{lang}] pares de imágenes auditivas (palabras de train)", flush=True)
        X1, X2, _ = paired_embeddings(j1, j2, loaders["train"], train_lab)
        W = fit_ridge(X1, X2, args.ridge)
        r2 = float(1 - ((apply_map(W, X1) - X2) ** 2).sum() / ((X2 - X2.mean(0)) ** 2).sum())
        T1, T2, TY = paired_embeddings(j1, j2, loaders["test"], test_lab)
        cand = torch.tensor(sorted(test_lab))
        clf2 = j2.model.classifier
        with torch.no_grad():
            fid = {"r2_train": r2, "n_pairs_train": int(len(X1)), "n_test_audio": int(len(TY)),
                   "judge2_own_test_acc": restricted_acc(clf2, T2.to(dev), TY, cand),
                   "judge2_on_mapped_judge1_test_acc": restricted_acc(clf2, apply_map(W, T1.to(dev)), TY, cand),
                   "judge1_own_test_acc": restricted_acc(j1.model.classifier, T1.to(dev), TY, cand)}
        res = {"lang": lang, "judge1": str(j1_dir.relative_to(ROOT)), "judge2": str(j2_dir.relative_to(ROOT)),
               "ridge": args.ridge, "map_fidelity": fid, "conditions": {}}
        print(f"[{lang}] traducción: {fid}", flush=True)
        for cond in args.conds:
            vals = []
            for run_dir in sorted((runs_root() / "reader" / cond / lang).glob("s*")):
                y, l, c, seed = reader_outputs(run_dir, lang, dev)
                with torch.no_grad():
                    a2 = restricted_acc(clf2, apply_map(W, y), l, c)
                    a1 = restricted_acc(j1.model.classifier, y, l, c)
                vals.append({"seed": seed, "judge2_acc": a2, "judge1_acc": a1})
            res["conditions"][cond] = {"runs": vals,
                                       "judge2_mean": statistics.mean(v["judge2_acc"] for v in vals),
                                       "judge2_sd": statistics.stdev(v["judge2_acc"] for v in vals),
                                       "judge1_mean": statistics.mean(v["judge1_acc"] for v in vals)}
        if "lectura" in res["conditions"] and "oraculo" in res["conditions"]:
            res["effect_judge2"] = res["conditions"]["lectura"]["judge2_mean"] - res["conditions"]["oraculo"]["judge2_mean"]
            res["effect_judge1"] = res["conditions"]["lectura"]["judge1_mean"] - res["conditions"]["oraculo"]["judge1_mean"]
        res.update(provenance=prov, created=datetime.now().isoformat(timespec="seconds"),
                   script="scripts/eval_independent_judge.py")
        (out_dir / f"{lang}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        summary[lang] = {"map_fidelity": fid, **{c: {k: round(v[k], 4) for k in ("judge2_mean", "judge2_sd", "judge1_mean")}
                                                for c, v in res["conditions"].items()},
                         "effect_judge2": res.get("effect_judge2"), "effect_judge1": res.get("effect_judge1")}
        print(json.dumps(summary[lang], ensure_ascii=False), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
