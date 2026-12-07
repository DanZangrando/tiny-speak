"""Paso 2, condición contexto (paper §3.4, §6.3): TinyEyes ve la letra con sus vecinas (±1).

Igual que training/step2_eyes.py, salvo:
- entrada: tres imágenes de letra como canales (anterior, letra, siguiente; en blanco en los bordes
  de la palabra), tomadas de las fuentes de la partición;
- ejemplos: cada letra de cada palabra del vocabulario de esa partición (train: las 800 palabras de
  train; val y test: las suyas, con sus fuentes nunca vistas);
- blanco: la regla con contexto de esa letra (``context_rules`` de letter_rules.json, sacadas de las
  palabras de train); si su contexto no apareció en train, la regla de la letra sola.

Exporta ``imagined.pt`` por PALABRA (la imagen depende del contexto): {split: {word_id: [serie (T, D)]}},
con ``draws`` series por palabra (otra imagen de cada letra en cada una). TinyReader lo usa con
``input = contexto``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from training.step2_eyes import (LETTERS_DIR, SILENCE, EyesModule, collate, evaluate, letter_rows, load_bank,
                                 load_image)
from utils.letter_rules import context_keys

ROOT = Path(__file__).resolve().parents[1]


def context_targets(lang: str, phon_index: Dict[str, int]):
    """(función palabra → [índices de clase por letra], reglas por letra) con la regla de contexto."""
    lr = json.loads((ROOT / "data" / "lexicon" / lang / "letter_rules.json").read_text(encoding="utf8"))
    ctx, rules = lr["context_rules"], lr["rules"]

    def for_word(word: str) -> List[List[int]]:
        out = []
        for key, ch in zip(context_keys(word), word):
            phs = (ctx.get(key) or rules[ch])["phonemes"] or [SILENCE]
            out.append([phon_index[p] for p in phs])
        return out
    return for_word


def image_pool(lang: str, split: str) -> Dict[str, List[str]]:
    pool: Dict[str, List[str]] = {}
    for r in letter_rows(lang, split):
        pool.setdefault(r["letter"], []).append(r["file"])
    return pool


class ContextLetters(Dataset):
    """Una muestra por letra de cada palabra; cada acceso toma otra imagen de cada letra (train) o
    una fija por semilla (val/test)."""

    def __init__(self, words: List[dict], for_word, pool, max_slots: int = 2, seed: int = 0, fixed: bool = False):
        self.items = [(w, i, t) for w in words for i, t in enumerate(for_word(w["word"]))]
        self.pool, self.max_slots, self.seed, self.fixed = pool, max_slots, seed, fixed
        self.rng = np.random.default_rng(seed)
        self.cache: Dict[str, torch.Tensor] = {}

    def __len__(self):
        return len(self.items)

    def _img(self, letter, rng):
        if letter is None:
            return torch.zeros(1, 64, 64)
        files = self.pool[letter]
        f = files[int(rng.integers(len(files)))]
        if f not in self.cache:
            self.cache[f] = load_image(LETTERS_DIR / f)
        return self.cache[f]

    def stack(self, word: str, i: int, rng) -> torch.Tensor:
        letters = [word[i - 1] if i else None, word[i], word[i + 1] if i + 1 < len(word) else None]
        return torch.cat([self._img(c, rng) for c in letters])

    def __getitem__(self, k):
        w, i, t = self.items[k]
        rng = np.random.default_rng(self.seed * 1_000_003 + k) if self.fixed else self.rng
        tgt = torch.full((self.max_slots,), -100, dtype=torch.long)
        tgt[:len(t)] = torch.tensor(t)
        return {"image": self.stack(w["word"], i, rng), "target": tgt, "n": len(t), "letter": w["word"][i], "file": w["word_id"]}


def train_eyes_context(lang: str, config: dict, output_dir: Path, seed: int = 0, history_path=None) -> dict:
    from training.callbacks import JsonlHistoryCallback
    from training.judge_gate import require_gate_dir
    from training.runner import _setup_run, run_provenance
    from training.step3_reader import vocab

    prov = run_provenance(output_dir)
    _setup_run(seed)
    judge_dir = config["phoneme_judge"].format(lang=lang)
    gates = [require_gate_dir(judge_dir, bool(config.get("allow_unvalidated_judge", False)))]
    bank = load_bank(judge_dir)
    for_word = context_targets(lang, bank["index"])
    words, _ = vocab(lang)
    by = {s: [w for w in words if w["split"] == s] for s in ("train", "val", "test")}
    pools = {s: image_pool(lang, s) for s in by}
    bs = int(config.get("batch_size", 128))
    ds = {s: ContextLetters(by[s], for_word, pools[s], seed=seed + i, fixed=s != "train") for i, s in enumerate(by)}
    loaders = {s: DataLoader(ds[s], batch_size=bs, shuffle=s == "train", num_workers=int(config.get("num_workers", 0)),
                             collate_fn=collate) for s in by}
    module = EyesModule(bank, lr=float(config.get("lr", 1e-3)), w_mse=float(config.get("w_mse", 1.0)),
                        w_ce=float(config.get("w_ce", 1.0)), w_count=float(config.get("w_count", 1.0)),
                        hidden_dim=int(config.get("hidden_dim", 256)), dropout=float(config.get("dropout", 0.1)),
                        in_channels=3)
    epochs = int(config.get("epochs", 30))
    ckpt = pl.callbacks.ModelCheckpoint(dirpath=str(output_dir), filename="best_model", monitor="val_letter_acc",
                                        mode="max", save_top_k=1)
    cbs = [ckpt] + ([JsonlHistoryCallback(str(history_path), max_epochs=epochs)] if history_path else [])
    trainer = pl.Trainer(max_epochs=epochs, accelerator="auto", devices=1, callbacks=cbs, enable_progress_bar=False,
                         deterministic=config.get("deterministic", "warn"), benchmark=False,
                         default_root_dir=str(Path(output_dir) / "lightning_logs"), log_every_n_steps=10)
    trainer.fit(module, loaders["train"], loaders["val"])
    best = EyesModule.load_from_checkpoint(ckpt.best_model_path, bank=bank, map_location="cpu")
    best.to("cuda" if torch.cuda.is_available() else "cpu")
    report = {"language": lang, "seed": seed, "config": config, "condition": "contexto",
              "phoneme_judge_sha256": bank.get("judge_sha256"), "val": evaluate(best, loaders["val"]),
              "test": evaluate(best, loaders["test"]), "best_epoch_checkpoint": Path(ckpt.best_model_path).name,
              "judge_gates": gates, "provenance": prov}
    (Path(output_dir) / "test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    export_imagined_words(best, ds, Path(output_dir) / "imagined.pt", seed,
                          {"train": int(config.get("train_draws", 10)), "val": int(config.get("eval_draws", 5)),
                           "test": int(config.get("eval_draws", 5))})
    return report


@torch.no_grad()
def export_imagined_words(module: EyesModule, ds: Dict[str, ContextLetters], path: Path, seed: int, draws: Dict[str, int]):
    out = {}
    for split, d in ds.items():
        rng = np.random.default_rng(10_000 + seed)
        words = {}
        for w, _, _ in d.items:
            words.setdefault(w["word_id"], w["word"])
        per = {}
        for wid, word in words.items():
            series = []
            for _ in range(draws[split]):
                imgs = torch.stack([d.stack(word, i, rng) for i in range(len(word))])
                series.append(torch.cat(module.imagine(imgs)))
            per[wid] = series
        out[split] = per
    torch.save(out, path)
