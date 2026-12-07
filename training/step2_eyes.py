"""Paso 2 (paper §3.2): TinyEyes aprende a imaginar el sonido por regla de cada letra suelta.

- Entrada: imágenes de data/visual/letters (scripts/render_letters.py), sólo las letras del idioma.
  train / val / test son grupos de diseño de fuente distintos: test mide una fuente nunca vista.
- Blanco: la regla de la letra (data/lexicon/<lang>/letter_rules.json); una regla vacía (letra
  muda) es la clase ``sil``. Cada fonema de la regla se representa por su centroide en el banco del
  juez de fonemas (utils/banks, scripts/build_centroids.py), que queda congelado.
- Pérdida: MSE al centroide + entropía cruzada del clasificador congelado del juez sobre cada imagen
  producida + entropía cruzada de cuántas imágenes produce (1 o 2).
- Balance: el mismo número de imágenes por letra (lo garantiza el render); cada época las recorre todas.
- Medida: una letra está bien si el juez etiqueta cada imagen producida como el fonema de la regla y
  la cantidad de imágenes es la correcta. Se informa por letra, en val y una vez en test.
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

from models.tiny_eyes import TinyEyesImaginer

ROOT = Path(__file__).resolve().parents[1]
LETTERS_DIR = ROOT / "data" / "visual" / "letters"
SILENCE = "sil"


def load_bank(judge_dir: str | Path) -> dict:
    bank = torch.load(Path(judge_dir) / "centroids.pt", map_location="cpu", weights_only=False)
    for k in ("classifier_weight", "classifier_bias"):
        if k not in bank:
            raise KeyError(f"{judge_dir}/centroids.pt no tiene {k}: regenerar con scripts/build_centroids.py")
    bank["index"] = {c: i for i, c in enumerate(bank["classes"])}
    return bank


def letter_targets(lang: str, phon_index: Dict[str, int]) -> Dict[str, List[int]]:
    """letra → índices de clase del juez de fonemas de su regla (silencio → ``sil``)."""
    rules = json.loads((ROOT / "data" / "lexicon" / lang / "letter_rules.json").read_text(encoding="utf8"))["rules"]
    out = {}
    for g, r in rules.items():
        if r["phonemes"] is None:
            raise ValueError(f"[{lang}] la letra {g!r} no tiene regla")
        phs = r["phonemes"] or [SILENCE]
        missing = [p for p in phs if p not in phon_index]
        if missing:
            raise KeyError(f"[{lang}] {g!r} → {missing}: no son clases del juez de fonemas")
        out[g] = [phon_index[p] for p in phs]
    return out


def letter_rows(lang: str, split: str, letters_dir: Path = LETTERS_DIR) -> List[dict]:
    u = json.loads((ROOT / "data" / "lexicon" / lang / "units.json").read_text(encoding="utf8"))
    letters = {x["letter"] for x in u["letters"]}
    with (letters_dir / "index.tsv").open(encoding="utf8", newline="") as fh:
        return [r for r in csv.DictReader(fh, delimiter="\t") if r["split"] == split and r["letter"] in letters]


def load_image(path: Path) -> torch.Tensor:
    from PIL import Image

    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(1.0 - a)[None]  # tinta = 1, fondo = 0


class LetterImages(Dataset):
    def __init__(self, rows: List[dict], targets: Dict[str, List[int]], max_slots: int = 2,
                 letters_dir: Path = LETTERS_DIR):
        self.rows, self.targets, self.max_slots, self.dir = rows, targets, max_slots, letters_dir
        self.cache: Dict[str, torch.Tensor] = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if r["file"] not in self.cache:
            self.cache[r["file"]] = load_image(self.dir / r["file"])
        t = self.targets[r["letter"]]
        tgt = torch.full((self.max_slots,), -100, dtype=torch.long)
        tgt[:len(t)] = torch.tensor(t)
        return {"image": self.cache[r["file"]], "target": tgt, "n": len(t), "letter": r["letter"], "file": r["file"]}


def collate(batch):
    return {"image": torch.stack([b["image"] for b in batch]), "target": torch.stack([b["target"] for b in batch]),
            "n": torch.tensor([b["n"] for b in batch]), "letter": [b["letter"] for b in batch],
            "file": [b["file"] for b in batch]}


class EyesModule(pl.LightningModule):
    def __init__(self, bank: dict, lr: float = 1e-3, w_mse: float = 1.0, w_ce: float = 1.0, w_count: float = 1.0,
                 hidden_dim: int = 256, max_slots: int = 2, dropout: float = 0.1, weight_decay: float = 1e-4,
                 in_channels: int = 1):
        super().__init__()
        self.save_hyperparameters(ignore=["bank"])
        D = bank["centroids"].size(1)
        self.model = TinyEyesImaginer(D, hidden_dim=hidden_dim, max_slots=max_slots, dropout=dropout,
                                      in_channels=in_channels)
        self.register_buffer("centroids", bank["centroids"].float())
        self.register_buffer("clf_w", bank["classifier_weight"].float())  # juez congelado: no son parámetros
        self.register_buffer("clf_b", bank["classifier_bias"].float())
        self.classes = list(bank["classes"])

    def judge_logits(self, v):
        return v @ self.clf_w.T + self.clf_b

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage):
        slots, count_logits = self(batch["image"])
        tgt, n = batch["target"], batch["n"]
        mask = tgt != -100
        loss_mse = F.mse_loss(slots[mask], self.centroids[tgt[mask]])
        logits = self.judge_logits(slots)  # (B, S, C)
        loss_ce = F.cross_entropy(logits[mask], tgt[mask])
        loss_n = F.cross_entropy(count_logits, n - 1)
        loss = self.hparams.w_mse * loss_mse + self.hparams.w_ce * loss_ce + self.hparams.w_count * loss_n
        with torch.no_grad():
            pred = logits.argmax(-1)
            slots_ok = ((pred == tgt) | ~mask).all(1)
            n_ok = count_logits.argmax(1) == (n - 1)
            acc = (slots_ok & n_ok).float().mean()
        bs = n.numel()
        self.log(f"{stage}_loss", loss, on_epoch=True, on_step=False, prog_bar=True, batch_size=bs)
        self.log(f"{stage}_letter_acc", acc, on_epoch=True, on_step=False, prog_bar=True, batch_size=bs)
        self.log(f"{stage}_mse", loss_mse, on_epoch=True, on_step=False, batch_size=bs)
        return loss

    def training_step(self, batch, i):
        return self._step(batch, "train")

    def validation_step(self, batch, i):
        return self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)

    @torch.no_grad()
    def imagine(self, images: torch.Tensor) -> List[torch.Tensor]:
        """Por imagen, la serie de imágenes auditivas que produce (1 o 2, según su cabeza de cantidad)."""
        self.eval()
        slots, count_logits = self(images.to(self.device))
        n = count_logits.argmax(1) + 1
        return [slots[i, :int(n[i])].cpu() for i in range(slots.size(0))]


@torch.no_grad()
def evaluate(module: EyesModule, loader) -> dict:
    """Exactitud por letra según el juez congelado (todas las imágenes y la cantidad correctas)."""
    module.eval()
    per_letter: Dict[str, List[int]] = {}
    mse = []
    for b in loader:
        slots, cl = module(b["image"].to(module.device))
        tgt, n = b["target"].to(module.device), b["n"].to(module.device)
        mask = tgt != -100
        pred = module.judge_logits(slots).argmax(-1)
        ok = (((pred == tgt) | ~mask).all(1) & (cl.argmax(1) == n - 1)).cpu().tolist()
        mse.append(F.mse_loss(slots[mask], module.centroids[tgt[mask]]).item())
        for letter, o in zip(b["letter"], ok):
            per_letter.setdefault(letter, []).append(int(o))
    acc = {k: float(np.mean(v)) for k, v in sorted(per_letter.items())}
    n_all = sum(len(v) for v in per_letter.values())
    return {"letter_accuracy": float(sum(sum(v) for v in per_letter.values()) / n_all),
            "balanced_letter_accuracy": float(np.mean(list(acc.values()))), "per_letter": acc,
            "worst_letters": sorted(acc, key=acc.get)[:8], "mse": float(np.mean(mse)), "n_images": n_all}


def build_loaders(lang: str, bank: dict, batch_size: int = 128, num_workers: int = 0):
    targets = letter_targets(lang, bank["index"])
    out = {}
    for split in ("train", "val", "test"):
        rows = letter_rows(lang, split)
        out[split] = DataLoader(LetterImages(rows, targets), batch_size=batch_size, shuffle=split == "train",
                                num_workers=num_workers, collate_fn=collate)
    return out, targets


def train_eyes(lang: str, config: dict, output_dir: Path, seed: int = 0, history_path=None) -> dict:
    from training.callbacks import JsonlHistoryCallback
    from training.runner import _setup_run, run_provenance

    prov = run_provenance(output_dir)
    _setup_run(seed)
    from training.judge_gate import require_gate_dir

    allow = bool(config.get("allow_unvalidated_judge", False))
    gates = [require_gate_dir(config["phoneme_judge"].format(lang=lang), allow)]
    bank = load_bank(config["phoneme_judge"].format(lang=lang))
    loaders, targets = build_loaders(lang, bank, int(config.get("batch_size", 128)), int(config.get("num_workers", 0)))
    module = EyesModule(bank, lr=float(config.get("lr", 1e-3)), w_mse=float(config.get("w_mse", 1.0)),
                        w_ce=float(config.get("w_ce", 1.0)), w_count=float(config.get("w_count", 1.0)),
                        hidden_dim=int(config.get("hidden_dim", 256)), dropout=float(config.get("dropout", 0.1)))
    epochs = int(config.get("epochs", 30))
    ckpt = pl.callbacks.ModelCheckpoint(dirpath=str(output_dir), filename="best_model", monitor="val_letter_acc",
                                        mode="max", save_top_k=1)
    cbs = [ckpt] + ([JsonlHistoryCallback(str(history_path), max_epochs=epochs)] if history_path else [])
    trainer = pl.Trainer(max_epochs=epochs, accelerator="auto", devices=1, callbacks=cbs, enable_progress_bar=False,
                         deterministic=config.get("deterministic", "warn"), benchmark=False,
                         default_root_dir=str(Path(output_dir) / "lightning_logs"), log_every_n_steps=10)
    trainer.fit(module, loaders["train"], loaders["val"])
    best = EyesModule.load_from_checkpoint(ckpt.best_model_path, bank=bank, map_location=module.device)
    best.to("cuda" if torch.cuda.is_available() else "cpu")
    report = {"language": lang, "seed": seed, "config": config, "phoneme_judge_sha256": bank.get("judge_sha256"),
              "rules": {g: [bank["classes"][i] for i in t] for g, t in targets.items()},
              "val": evaluate(best, loaders["val"]), "test": evaluate(best, loaders["test"]),
              "best_epoch_checkpoint": Path(ckpt.best_model_path).name, "judge_gates": gates, "provenance": prov}
    (Path(output_dir) / "test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    export_imagined(best, lang, Path(output_dir) / "imagined.pt")
    return report


@torch.no_grad()
def export_imagined(module: EyesModule, lang: str, path: Path) -> None:
    """Lo que TinyEyes (congelado) imagina para cada imagen de letra: {split: {letra: [serie (n, D), ...]}}.
    TinyReader lo usa como entrada en la condición de lectura (paso 3)."""
    out = {}
    for split in ("train", "val", "test"):
        per = {}
        rows = letter_rows(lang, split)
        for i in range(0, len(rows), 256):
            chunk = rows[i:i + 256]
            imgs = torch.stack([load_image(LETTERS_DIR / r["file"]) for r in chunk])
            for r, seq in zip(chunk, module.imagine(imgs)):
                per.setdefault(r["letter"], []).append(seq)
        out[split] = per
    torch.save(out, path)
