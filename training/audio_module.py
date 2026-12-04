"""PyTorch Lightning module para entrenar TinyEars."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from models import TinyEars
from utils.audio import AUDIO_EMBED_DIM


class TinyEarsLightning(pl.LightningModule):
    """LightningModule para entrenar TinyEars (Custom CNN+Transformer)."""

    def __init__(
        self,
        class_names: Sequence[str],
        *,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        hidden_dim: int = 256,
        num_conv_layers: int = 3,
        num_transformer_layers: int = 2,
        nhead: int = 4,
        cmvn: bool = False,
        spec_augment: dict | None = None,
        voice_norm: dict | None = None,
        topk: Iterable[int] | None = (1, 3, 5),
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=("class_names",))

        self.class_names = list(class_names)
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        if not self.class_names:
            raise ValueError("Se requieren clases para inicializar TinyEarsLightning")

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.topk = tuple(sorted(set(topk or (1,))))

        self.model = TinyEars(
            num_classes=len(self.class_names),
            hidden_dim=hidden_dim,
            num_conv_layers=num_conv_layers,
            num_transformer_layers=num_transformer_layers,
            nhead=nhead,
            cmvn=cmvn,
            spec_augment=spec_augment,
        )

        self._validation_buffer: List[Dict] = []
        self._test_buffer: List[Dict] = []

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------
    def _norm_for(self, voice_ids: List[str] | None):
        """(media, desvío) de cada voz del lote, de ``voice_norm`` {voz: [media, desvío]} (por hablante)."""
        vn = self.hparams.get("voice_norm")
        if not vn or voice_ids is None:
            return None
        from training.piper_dataset import voice_group

        voice_ids = [v if v in vn else voice_group(v) for v in voice_ids]
        missing = sorted(set(voice_ids) - set(vn))
        if missing:
            raise KeyError(f"sin estadísticas de normalización para las voces {missing}")
        mean = torch.tensor([vn[v][0] for v in voice_ids], device=self.device)
        std = torch.tensor([vn[v][1] for v in voice_ids], device=self.device)
        return mean, std

    def forward(self, waveforms: List[torch.Tensor], voice_ids: List[str] | None = None) -> torch.Tensor:
        # TinyEars espera (B, T)
        # Si viene lista de tensores, padear
        lengths = None
        if isinstance(waveforms, list):
            from torch.nn.utils.rnn import pad_sequence
            lengths = torch.tensor([w.shape[-1] for w in waveforms], device=self.device)
            waveforms = pad_sequence(waveforms, batch_first=True).to(self.device)

        logits, _ = self.model(waveforms, lengths, self._norm_for(voice_ids))
        return logits

    def embed(self, waveforms: List[torch.Tensor], voice_ids: List[str] | None = None) -> torch.Tensor:
        """Imagen auditiva (B, D): la entrada del clasificador, con la misma normalización por
        hablante con la que se entrenó el juez."""
        from torch.nn.utils.rnn import pad_sequence

        lengths = torch.tensor([w.shape[-1] for w in waveforms], device=self.device)
        x = pad_sequence([w.to(self.device) for w in waveforms], batch_first=True)
        pooled, _ = self.model.embed(x, lengths, self._norm_for(voice_ids))
        return pooled

    # ------------------------------------------------------------------
    # Training & evaluation steps
    # ------------------------------------------------------------------
    def _shared_step(self, batch: Dict, stage: str) -> torch.Tensor:
        waveforms = [w.to(self.device) for w in batch["waveforms"]]
        labels = batch["label"].to(self.device)

        voice_ids = [m.get("voice_id") for m in batch["metadata"]] if batch.get("metadata") else None
        logits = self.forward(waveforms, voice_ids)
        loss = F.cross_entropy(logits, labels)

        metrics = self._compute_topk(logits, labels)
        bs = labels.size(0)
        self.log(
            f"{stage}_loss",
            loss,
            prog_bar=True,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
            batch_size=bs,
        )
        for k, acc in metrics.items():
            self.log(
                f"{stage}_top{k}",
                acc,
                prog_bar=(k == 1),
                sync_dist=True,
                on_step=False,
                on_epoch=True,
                batch_size=bs,
            )
            # Alias genérico para la interfaz
            if k == 1:
                self.log(f"{stage}_acc", acc, on_step=False, on_epoch=True, sync_dist=True, batch_size=bs)

        if stage in {"val", "test"}:
            buffer = self._validation_buffer if stage == "val" else self._test_buffer
            buffer.append(self._pack_predictions(batch, logits))

        return loss

    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:  # noqa: D401
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:  # noqa: D401
        return self._shared_step(batch, "val")

    def test_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:  # noqa: D401
        return self._shared_step(batch, "test")

    # ------------------------------------------------------------------
    # Optimiser & scheduler
    # ------------------------------------------------------------------
    def configure_optimizers(self):  # noqa: D401
        parameters = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------
    def _compute_topk(self, logits: torch.Tensor, labels: torch.Tensor) -> Dict[int, float]:
        max_k = min(max(self.topk), logits.size(1))
        _, pred = logits.topk(max_k, dim=1)
        pred = pred.t()
        correct = pred.eq(labels.view(1, -1).expand_as(pred))

        metrics: Dict[int, float] = {}
        batch_size = labels.size(0)
        for k in self.topk:
            topk_correct = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            metrics[k] = (topk_correct.mul_(100.0 / batch_size)).item()
        return metrics

    def _pack_predictions(self, batch: Dict, logits: torch.Tensor) -> Dict[str, List]:
        probs = torch.softmax(logits.detach().cpu(), dim=-1)
        topk = min(5, probs.size(1))
        top_vals, top_idx = torch.topk(probs, topk, dim=-1)
        return {
            "words": list(batch["words"]),
            "true_labels": batch["label"].detach().cpu().tolist(),
            "probabilities": probs.tolist(),
            "top_indices": top_idx.tolist(),
            "top_scores": top_vals.tolist(),
        }

    # Buffers expuestos para análisis -----------------------------------
    @property
    def validation_predictions(self) -> List[Dict]:
        return self._validation_buffer

    @property
    def test_predictions(self) -> List[Dict]:
        return self._test_buffer

    def on_validation_epoch_start(self) -> None:  # noqa: D401
        self._validation_buffer.clear()

    def on_test_epoch_start(self) -> None:  # noqa: D401
        self._test_buffer.clear()
