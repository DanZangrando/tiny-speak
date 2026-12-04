"""Imágenes auditivas de referencia (centroides) de un juez congelado: el blanco de TinyEyes y TinyReader.

El centroide de una clase es el promedio, sobre los ejemplos de TRAIN del juez, de su imagen
auditiva: la entrada del clasificador (TinyEars.embed: promedio enmascarado de la salida del
Transformer), calculada con la misma normalización por hablante con la que se entrenó el juez.
Un banco por idioma y por juez; nunca se mezclan idiomas.

Controles de calidad que se guardan junto al banco (paper §6.1, compuerta):
- ``centroid_self_accuracy``: fracción de clases cuyo centroide el clasificador del juez etiqueta
  como esa misma clase (si TinyEyes produjera exactamente el centroide, ¿el juez acertaría?).
- ``nearest_centroid_test_accuracy``: exactitud en test asignando cada ejemplo al centroide más cercano.
- separación por clase: distancia al centroide más cercano de otra clase, sobre la dispersión
  dentro de la clase (raíz de la distancia cuadrática media de sus ejemplos a su centroide).
"""
from __future__ import annotations

from typing import Dict, List

import torch


@torch.no_grad()
def embed_loader(model, loader, max_batches: int | None = None):
    """(embeddings (N, D) en CPU, etiquetas (N,)) de un loader de juez."""
    model.eval()
    embs, labels = [], []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        e = model.embed(batch["waveforms"], [m["voice_id"] for m in batch["metadata"]])
        embs.append(e.float().cpu())
        labels.append(batch["label"].cpu())
    return torch.cat(embs), torch.cat(labels)


def centroids_from(embs: torch.Tensor, labels: torch.Tensor, n_classes: int):
    """(centroides (C, D), cantidad por clase (C,), dispersión por clase (C,))."""
    D = embs.size(1)
    s = torch.zeros(n_classes, D).index_add_(0, labels, embs)
    sq = torch.zeros(n_classes).index_add_(0, labels, (embs ** 2).sum(1))
    n = torch.bincount(labels, minlength=n_classes).float()
    if (n == 0).any():
        missing = torch.nonzero(n == 0).flatten().tolist()
        raise ValueError(f"clases sin ejemplos de train: {missing[:10]}")
    mu = s / n[:, None]
    spread = (sq / n - (mu ** 2).sum(1)).clamp_min(0).sqrt()
    return mu, n.long(), spread


@torch.no_grad()
def quality(model, mu: torch.Tensor, spread: torch.Tensor, class_names: List[str],
            test_embs: torch.Tensor | None = None, test_labels: torch.Tensor | None = None) -> Dict:
    dev = next(model.parameters()).device
    logits = model.model.classifier(mu.to(dev)).cpu()
    self_ok = logits.argmax(1) == torch.arange(len(class_names))
    d = torch.cdist(mu, mu)
    d.fill_diagonal_(float("inf"))
    d_nn, nn_idx = d.min(1)
    ratio = d_nn / spread.clamp_min(1e-8)
    out = {
        "n_classes": len(class_names),
        "centroid_self_accuracy": float(self_ok.float().mean()),
        "centroids_misclassified": [{"class": class_names[i], "as": class_names[int(logits[i].argmax())]}
                                    for i in torch.nonzero(~self_ok).flatten().tolist()],
        "separation_ratio": {"min": float(ratio.min()), "median": float(ratio.median()), "mean": float(ratio.mean())},
        "per_class": {class_names[i]: {"nearest": class_names[int(nn_idx[i])], "d_nearest": round(float(d_nn[i]), 4),
                                       "spread": round(float(spread[i]), 4), "ratio": round(float(ratio[i]), 4),
                                       "self_classified": bool(self_ok[i])} for i in range(len(class_names))},
    }
    if test_embs is not None:
        pred = torch.cdist(test_embs, mu).argmin(1)
        out["nearest_centroid_test_accuracy"] = float((pred == test_labels).float().mean())
        out["classifier_test_accuracy"] = float(
            (model.model.classifier(test_embs.to(dev)).cpu().argmax(1) == test_labels).float().mean())
        out["n_test"] = int(test_labels.numel())
    return out
