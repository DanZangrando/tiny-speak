"""
TinyEyes - Visual Pathway (Vía Visual).

Simula el flujo ventral de la corteza visual (V1 → V2 → V4 → IT).
Arquitectura CNN diseñada desde cero para el reconocimiento de grafemas.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyEyes(nn.Module):
    """
    Vía Visual personalizada (TinyEyes).

    Pipeline:
        Imagen (B, 3, 64, 64)
        → Conv Block ×4  (simulando V1 → V2 → V4 → IT)
        → AdaptiveAvgPool
        → Classifier

    Retorna (logits, embedding) para compatibilidad con el sistema.
    """

    def __init__(self, num_classes: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        def conv_block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(3, 64),          # 64×64 → 32×32  (V1)
            conv_block(64, 128),        # 32×32 → 16×16  (V2)
            conv_block(128, 256),       # 16×16 → 8×8    (V4)
            conv_block(256, hidden_dim), # 8×8  → 4×4    (IT)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def update_num_classes(self, num_classes: int) -> None:
        """Reinstancia el clasificador con un nuevo número de clases."""
        device = next(self.parameters()).device
        self.classifier = nn.Linear(self.hidden_dim, num_classes).to(device)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, 64, 64)

        Returns:
            logits:    (B, num_classes)
            embedding: (B, hidden_dim)
        """
        x = self.features(x)
        x = self.avgpool(x)
        embedding = torch.flatten(x, 1)  # (B, hidden_dim)
        logits = self.classifier(embedding)
        return logits, embedding


class TinyEyesImaginer(nn.Module):
    """Paso 2 (paper §3.2): imagen de UNA letra suelta → imagen auditiva de su sonido por regla.

    La regla de una letra tiene 1 o 2 fonemas (``x`` → /k s/); el silencio es un fonema más (la clase
    ``sil`` del juez). La red produce ``max_slots`` imágenes auditivas y una cabeza que decide cuántas
    usar. Las imágenes viven en el espacio del juez de fonemas (la entrada de su clasificador).

    Entrada (B, 1, 64, 64) en gris; salida (slots (B, max_slots, out_dim), count_logits (B, max_slots)).
    """

    def __init__(self, out_dim: int, hidden_dim: int = 256, max_slots: int = 2, dropout: float = 0.1,
                 in_channels: int = 1) -> None:
        """``in_channels`` = 3 en la condición contexto: letra anterior, letra y siguiente como canales."""
        super().__init__()
        self.out_dim, self.max_slots = out_dim, max_slots

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(in_channels, 32), block(32, 64), block(64, 128), block(128, hidden_dim))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(nn.Linear(hidden_dim, 512), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(512, out_dim * max_slots))
        self.count = nn.Linear(hidden_dim, max_slots)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.flatten(self.pool(self.features(x)), 1)
        return self.head(h).view(-1, self.max_slots, self.out_dim), self.count(h)
