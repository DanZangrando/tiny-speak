"""Paso 3 (paper §3.3–3.4): TinyReader aprende a imaginar la palabra a partir de la serie de fonemas.

Entrada por palabra: por cada letra, en orden, una o dos imágenes auditivas de fonemas. Según la
condición (``input``):
- ``lectura``: lo que TinyEyes (congelado) imagina para una imagen de esa letra, elegida al azar en
  cada época entre las fuentes de la partición (train: fuentes de train; val/test: las suyas).
- ``regla``: los centroides del sonido por regla de cada letra (lectura sin el error de TinyEyes).
- ``oraculo``: los centroides de los fonemas REALES de cada letra en esa palabra (alineación de
  align.tsv; una letra muda es ``sil``). Mismo largo que la lectura: la diferencia es sólo ortográfica.

Orden (``order``, control nulo, 2026-12-07):
- ``normal``: las letras en el orden de la palabra.
- ``barajado``: las letras en un orden al azar, distinto en cada acceso (los fonemas de una misma
  letra quedan juntos). TinyReader recibe qué sonidos hay pero no en qué orden: si llegara igual a
  la palabra, la medida no exigiría síntesis (unir en orden), sólo reconocer un conjunto.

Sin entrenar (``untrained``, control nulo): se evalúa TinyReader con sus pesos iniciales al azar.
Muestra que la lectura de palabras nuevas sale del aprendizaje y no de la arquitectura o del juez.

Blanco (``target``):
- ``juez``: el centroide de la palabra en el banco del juez de palabras (congelado).
- ``azar``: un vector al azar por palabra con la misma media y desvío por dimensión que los
  centroides. Control: si con blancos al azar se generaliza igual a palabras no leídas, el espacio
  del juez no aporta (revisión 2026-12-04).

Pérdida: MSE al blanco + entropía cruzada SÓLO sobre las palabras de train (las de val y test nunca
aparecen como negativas). ``ce = juez`` usa el clasificador congelado del juez restringido a train;
``ce = prototipo`` usa −distancia² a los blancos de train (la única posible con blancos al azar).

Medida: con las palabras de una partición como candidatas (200 de val o de test, nunca leídas),
``judge_acc`` = el juez restringido a esas candidatas elige la palabra correcta; ``nearest_acc`` = el
blanco más cercano es el correcto. Cada palabra se ve una vez por época (balance uniforme).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.tiny_reader import TinyReaderSynthesis
from training.step2_eyes import SILENCE, load_bank
from utils.g2p_align import parse_alignment

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("lectura", "regla", "oraculo")
ORDERS = ("normal", "barajado")
TARGETS = ("juez", "azar")


def vocab(lang: str) -> List[dict]:
    from workspace import lexicon_input, rules_path

    lex = lexicon_input(lang)
    with (lex / "vocab.tsv").open(encoding="utf8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    with (lex / "align.tsv").open(encoding="utf8", newline="") as fh:
        al = {r["word"]: parse_alignment(r["alignment"]) for r in csv.DictReader(fh, delimiter="\t") if r["alignment"]}
    rules = json.loads(rules_path(lang).read_text(encoding="utf8"))
    info = {w["word_id"]: w for w in rules["words"]}
    for r in rows:
        r["alignment"] = al[r["word"]]
        r["repair_distance"] = info[r["word_id"]]["repair_distance"]
        r["collides_within_split"] = bool(info[r["word_id"]]["collides_within_split"])
    return rows, rules["rules"]


class LetterSource:
    """Arma, para una palabra y una condición, la serie (T, D) de imágenes auditivas de fonemas."""

    def __init__(self, cond: str, phon_bank: dict, rules: dict, imagined: dict | None, shuffle: bool = False):
        self.cond, self.mu, self.idx, self.rules, self.imagined = cond, phon_bank["centroids"].float(), phon_bank["index"], rules, imagined
        self.shuffle = shuffle

    def _cent(self, phs) -> torch.Tensor:
        phs = list(phs) or [SILENCE]
        return self.mu[[self.idx[p] for p in phs]]

    def series(self, word: dict, split: str, rng: np.random.Generator) -> torch.Tensor:
        parts = []
        for g, chunk in word["alignment"]:
            if self.cond == "oraculo":
                parts.append(self._cent(chunk))
            elif self.cond == "regla":
                parts.append(self._cent(self.rules[g]["phonemes"]))
            else:
                pool = self.imagined[split][g]
                parts.append(pool[int(rng.integers(len(pool)))])
        if self.shuffle:  # control de orden: se barajan las letras, cada una con sus fonemas
            parts = [parts[k] for k in rng.permutation(len(parts))]
        return torch.cat(parts)


class WordSeries(Dataset):
    """Train: una serie nueva por acceso (otra imagen de cada letra). Val/test: ``draws`` series fijas por palabra."""

    def __init__(self, words, labels, source: LetterSource, split: str, seed: int, draws: int | None = None):
        self.words, self.labels, self.source, self.split, self.seed = words, labels, source, split, seed
        self.fixed = None
        if draws is not None:
            rng = np.random.default_rng(seed)
            self.fixed = [(source.series(w, split, rng), lab, i) for d in range(draws)
                          for i, (w, lab) in enumerate(zip(words, labels))]
        self.epoch_rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.fixed) if self.fixed is not None else len(self.words)

    def __getitem__(self, i):
        if self.fixed is not None:
            x, lab, wi = self.fixed[i]
            return x, lab, wi
        return self.source.series(self.words[i], self.split, self.epoch_rng), self.labels[i], i


def collate(batch):
    xs, labels, wi = zip(*batch)
    lengths = torch.tensor([x.size(0) for x in xs])
    return torch.nn.utils.rnn.pad_sequence(list(xs), batch_first=True), lengths, torch.tensor(labels), torch.tensor(wi)


class ReaderModule(pl.LightningModule):
    def __init__(self, targets: torch.Tensor, train_idx: List[int], eval_idx: Dict[str, List[int]],
                 clf_w: torch.Tensor | None, clf_b: torch.Tensor | None, ce: str = "juez", lr: float = 1e-3,
                 w_mse: float = 1.0, w_ce: float = 1.0, hidden_dim: int = 256, num_layers: int = 2,
                 dropout: float = 0.1, weight_decay: float = 1e-4, in_dim: int = 256):
        super().__init__()
        self.save_hyperparameters(ignore=["targets", "clf_w", "clf_b", "train_idx", "eval_idx"])
        self.model = TinyReaderSynthesis(in_dim, targets.size(1), hidden_dim, num_layers, dropout)
        self.register_buffer("targets", targets.float())
        self.register_buffer("train_idx", torch.tensor(train_idx))
        self.eval_idx = {k: torch.tensor(v) for k, v in eval_idx.items()}
        if clf_w is not None:  # blancos del juez: su clasificador también sirve para medir
            self.register_buffer("clf_w", clf_w.float())
            self.register_buffer("clf_b", clf_b.float())
        self._val = []

    def forward(self, x, lengths):
        return self.model(x, lengths)

    def class_logits(self, y, idx):
        """Puntaje de cada palabra candidata ``idx`` para la salida ``y``."""
        if self.hparams.ce == "juez":
            return y @ self.clf_w[idx].T + self.clf_b[idx]
        return -torch.cdist(y, self.targets[idx]) ** 2

    def training_step(self, batch, i):
        x, lengths, lab, _ = batch
        y = self(x, lengths)
        loss_mse = F.mse_loss(y, self.targets[lab])
        pos = {int(v): k for k, v in enumerate(self.train_idx.tolist())}
        local = torch.tensor([pos[int(l)] for l in lab], device=y.device)
        loss_ce = F.cross_entropy(self.class_logits(y, self.train_idx), local)
        loss = self.hparams.w_mse * loss_mse + self.hparams.w_ce * loss_ce
        self.log_dict({"train_loss": loss, "train_mse": loss_mse}, on_epoch=True, on_step=False, batch_size=lab.numel())
        return loss

    def validation_step(self, batch, i):
        x, lengths, lab, _ = batch
        self._val.append((self(x, lengths).detach(), lab))

    def on_validation_epoch_end(self):
        y = torch.cat([a for a, _ in self._val])
        lab = torch.cat([b for _, b in self._val])
        self._val = []
        m = score(self, y, lab, self.eval_idx["val"].to(y.device))
        for k, v in m.items():
            self.log(f"val_{k}", v, prog_bar=k in ("judge_acc", "nearest_acc"))

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)


@torch.no_grad()
def score(module: ReaderModule, y, lab, cand) -> Dict[str, float]:
    pos = {int(v): k for k, v in enumerate(cand.tolist())}
    local = torch.tensor([pos[int(l)] for l in lab], device=y.device)
    nearest = (torch.cdist(y, module.targets[cand]).argmin(1) == local).float().mean()
    out = {"nearest_acc": float(nearest), "mse": float(F.mse_loss(y, module.targets[lab]))}
    if hasattr(module, "clf_w"):
        out["judge_acc"] = float(((y @ module.clf_w[cand].T + module.clf_b[cand]).argmax(1) == local).float().mean())
    return out


def random_targets(mu: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(10_007 + seed)
    return mu.mean(0) + mu.std(0) * torch.randn(mu.shape, generator=g)


def train_reader(lang: str, config: dict, output_dir: Path, seed: int = 0, history_path=None) -> dict:
    from training.callbacks import JsonlHistoryCallback
    from training.runner import _setup_run, run_provenance

    cond, target, order = config["input"], config.get("target", "juez"), config.get("order", "normal")
    if cond not in INPUTS or target not in TARGETS or order not in ORDERS:
        raise ValueError(f"condición desconocida: input={cond} target={target} order={order}")
    untrained = bool(config.get("untrained", False))
    ce = config.get("ce", "juez" if target == "juez" else "prototipo")
    if target == "azar" and ce == "juez":
        raise ValueError("con blancos al azar el clasificador del juez no tiene sentido: ce = prototipo")
    prov = run_provenance(output_dir)
    _setup_run(seed)
    from training.judge_gate import require_gate_dir

    allow = bool(config.get("allow_unvalidated_judge", False))
    gates = [require_gate_dir(config[k].format(lang=lang), allow) for k in ("phoneme_judge", "word_judge")]
    phon = load_bank(config["phoneme_judge"].format(lang=lang))
    wbank = load_bank(config["word_judge"].format(lang=lang))
    words, rules = vocab(lang)
    widx = wbank["index"]
    missing = [w["word_id"] for w in words if w["word_id"] not in widx]
    if missing:
        raise KeyError(f"[{lang}] {len(missing)} palabras sin clase en el juez de palabras: {missing[:5]}")
    if wbank["classifier_weight"].size(0) != len(wbank["classes"]):
        raise ValueError("el clasificador del juez de palabras no coincide con su banco")
    imagined = None
    if cond == "lectura":
        imagined = torch.load(Path(config["eyes"].format(lang=lang)) / "imagined.pt", weights_only=False)
    targets = wbank["centroids"].float() if target == "juez" else random_targets(wbank["centroids"].float(), seed)
    src = LetterSource(cond, phon, rules, imagined, shuffle=order == "barajado")
    by = {s: [w for w in words if w["split"] == s] for s in ("train", "val", "test")}
    lab = {s: [widx[w["word_id"]] for w in by[s]] for s in by}
    draws = int(config.get("eval_draws", 5 if cond == "lectura" or order == "barajado" else 1))
    bs, nw = int(config.get("batch_size", 64)), int(config.get("num_workers", 0))
    loaders = {
        "train": DataLoader(WordSeries(by["train"], lab["train"], src, "train", seed), batch_size=bs, shuffle=True,
                            num_workers=nw, collate_fn=collate),
        "val": DataLoader(WordSeries(by["val"], lab["val"], src, "val", seed + 1, draws), batch_size=256, collate_fn=collate),
        "test": DataLoader(WordSeries(by["test"], lab["test"], src, "test", seed + 2, draws), batch_size=256, collate_fn=collate),
    }
    module = ReaderModule(targets, lab["train"], {"val": lab["val"], "test": lab["test"]},
                          wbank["classifier_weight"] if target == "juez" else None,
                          wbank["classifier_bias"] if target == "juez" else None, ce=ce, lr=float(config.get("lr", 1e-3)),
                          w_mse=float(config.get("w_mse", 1.0)), w_ce=float(config.get("w_ce", 1.0)),
                          hidden_dim=int(config.get("hidden_dim", 256)), num_layers=int(config.get("num_layers", 2)),
                          dropout=float(config.get("dropout", 0.1)), in_dim=phon["centroids"].size(1))
    select = config.get("select", "val_judge_acc" if ce == "juez" else "val_nearest_acc")
    epochs = int(config.get("epochs", 100))
    ckpt = pl.callbacks.ModelCheckpoint(dirpath=str(output_dir), filename="best_model", monitor=select, mode="max", save_top_k=1)
    cbs = [ckpt] + ([JsonlHistoryCallback(str(history_path), max_epochs=epochs)] if history_path else [])
    trainer = pl.Trainer(max_epochs=epochs, accelerator="auto", devices=1, callbacks=cbs, enable_progress_bar=False,
                         deterministic=config.get("deterministic", "warn"), benchmark=False, log_every_n_steps=5,
                         default_root_dir=str(Path(output_dir) / "lightning_logs"))
    if untrained:  # control nulo: los pesos iniciales (con la semilla de la corrida), sin ajuste
        best_epoch, best_val = -1, None
    else:
        trainer.fit(module, loaders["train"], loaders["val"])
        state = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)
        module.load_state_dict(state["state_dict"])
        best_epoch, best_val = int(state["epoch"]), float(ckpt.best_model_score)
    module.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    report = {"language": lang, "seed": seed, "config": config, "input": cond, "target": target, "ce": ce,
              "order": order, "untrained": untrained,
              "select": select, "best_epoch": best_epoch, "best_val": best_val,
              "eval_draws": draws, "phoneme_judge_sha256": phon.get("judge_sha256"),
              "word_judge_sha256": wbank.get("judge_sha256"), "judge_gates": gates, "provenance": prov}
    for split in ("val", "test"):
        ys, labs, wis = [], [], []
        with torch.no_grad():
            for x, lengths, l, wi in loaders[split]:
                ys.append(module(x.to(module.device), lengths))
                labs.append(l.to(module.device))
                wis.append(wi)
        y, l, wi = torch.cat(ys), torch.cat(labs), torch.cat(wis)
        cand = module.eval_idx[split].to(y.device)
        report[split] = score(module, y, l, cand)
        report[split]["chance"] = 1.0 / len(cand)
        report[split]["per_word"] = per_word(module, y, l, wi, cand, by[split])
    (Path(output_dir) / "test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report


@torch.no_grad()
def per_word(module, y, lab, wi, cand, words) -> List[dict]:
    pos = {int(v): k for k, v in enumerate(cand.tolist())}
    local = torch.tensor([pos[int(x)] for x in lab], device=y.device)
    near = (torch.cdist(y, module.targets[cand]).argmin(1) == local).float().cpu()
    judge = ((y @ module.clf_w[cand].T + module.clf_b[cand]).argmax(1) == local).float().cpu() if hasattr(module, "clf_w") else None
    out = []
    for k, w in enumerate(words):
        sel = (wi == k)
        row = {"word_id": w["word_id"], "word": w["word"], "n_letters": int(w["n_letters"]),
               "n_phonemes": int(w["n_phonemes"]), "repair_distance": w["repair_distance"],
               "collides_within_split": w["collides_within_split"], "nearest_acc": float(near[sel].mean())}
        if judge is not None:
            row["judge_acc"] = float(judge[sel].mean())
        out.append(row)
    return out
