"""
TinyEars - Phonological Pathway (Vía Auditiva).

Simula la corteza auditiva: Waveform → MelSpectrogram → CNN → Transformer → Embeddings.
Diseñada desde cero para ser "Tiny" y biológicamente plausible.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ===========================================================================
# POSITIONAL ENCODING
# ===========================================================================

class PositionalEncoding(nn.Module):
    """Codificación posicional sinusoidal estándar (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [Batch, SeqLen, Dim]  (batch_first=True)
        """
        # pe shape: (max_len, 1, d_model) → transpose for batch_first
        x = x + self.pe[: x.size(1)].transpose(0, 1)
        return self.dropout(x)


# ===========================================================================
# PHONOLOGICAL PATHWAY  (TinyEars)
# ===========================================================================

class TinyEars(nn.Module):
    """
    Vía Fonológica personalizada (TinyEars).

    Pipeline:
        Waveform (T,)
        → MelSpectrogram (n_mels, T_spec)
        → Log-Mel
        → CNN Feature Extractor  (hidden_dim, T')
        → Positional Encoding
        → Transformer Encoder    (hidden_dim, T')
        → Mean Pooling + Classifier
    """

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 256,
        num_conv_layers: int = 3,
        num_transformer_layers: int = 2,
        nhead: int = 4,
        sample_rate: int = 16_000,
        n_mels: int = 80,
        cmvn: bool = False,
        spec_augment: dict | None = None,
    ) -> None:
        """``cmvn``: normaliza cada log-mel por enunciado (media 0 y desvío 1 por banda, sobre los
        cuadros reales): saca el volumen y el timbre medio de cada hablante. ``spec_augment``:
        {"freq": F, "time": T, "n": n} tapa n bandas de hasta F y n tramos de hasta T cuadros al
        entrenar (Park et al. 2019). Los dos apagados por defecto: los checkpoints viejos no los usan."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cmvn = cmvn
        self.spec_augment = dict(spec_augment) if spec_augment else None

        # --- 0. Audio Transform (Waveform → MelSpectrogram) ---
        try:
            import torchaudio

            self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_mels=n_mels,
                n_fft=400,
                hop_length=160,
            )
        except ImportError:
            raise ImportError(
                "torchaudio es necesario para TinyEars. "
                "Instálalo con: pip install torchaudio"
            )

        # --- 1. CNN Feature Extractor ---
        layers: list[nn.Module] = []
        in_channels = n_mels
        for i in range(num_conv_layers):
            out_channels = hidden_dim if i == num_conv_layers - 1 else 64 * (2**i)
            layers.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=2, padding=2),
                    nn.GroupNorm(out_channels // 8 if out_channels > 8 else 1, out_channels),
                    nn.GELU(),
                ]
            )
            in_channels = out_channels

        self.feature_extractor = nn.Sequential(*layers)
        self.post_extract_proj = nn.Linear(in_channels, hidden_dim)

        # --- 2. Positional Encoding ---
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout=0.1)

        # --- 3. Transformer Encoder ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        # --- 4. Classifier ---
        self.classifier = nn.Linear(hidden_dim, num_classes)

        # Para compatibilidad con Reader (target layer)
        self.target_layer = num_transformer_layers - 1

    def update_num_classes(self, num_classes: int) -> None:
        """Reinstancia el clasificador con un nuevo número de clases."""
        device = next(self.parameters()).device
        self.classifier = nn.Linear(self.hidden_dim, num_classes).to(device)

    # ------------------------------------------------------------------
    # Feature extraction helpers
    # ------------------------------------------------------------------

    def log_mel(self, waveforms: torch.Tensor, lengths: torch.Tensor | None = None,
                norm: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """Waveforms (B, T) → log-mel (B, n_mels, T_spec), con CMVN y SpecAugment si están activos.
        ``norm`` = (media, desvío), cada uno (B, n_mels): normalización por hablante, con las
        estadísticas de todo el audio de esa voz (no del enunciado)."""
        x = torch.log(self.mel_spectrogram(waveforms) + 1e-9)
        if norm is not None:
            x = (x - norm[0].to(x)[:, :, None]) / norm[1].to(x)[:, :, None]
        B, F, T = x.shape
        if lengths is None:
            real = torch.ones(B, T, dtype=torch.bool, device=x.device)
        else:
            n = (lengths.to(x.device) // self.mel_spectrogram.hop_length + 1).clamp(1, T)
            real = torch.arange(T, device=x.device)[None, :] < n[:, None]
        if self.cmvn:
            m = real[:, None, :].to(x.dtype)
            cnt = m.sum(-1, keepdim=True)
            mean = (x * m).sum(-1, keepdim=True) / cnt
            var = (((x - mean) * m) ** 2).sum(-1, keepdim=True) / cnt
            x = ((x - mean) / (var.sqrt() + 1e-5)) * m  # el relleno queda en 0 = la media
        if self.training and self.spec_augment:
            x = x.clone()
            n_masks = int(self.spec_augment.get("n", 1))
            fill = 0.0 if self.cmvn else float(x.mean())
            for b in range(B):
                t_real = int(real[b].sum())
                for _ in range(n_masks):
                    f = int(torch.randint(0, int(self.spec_augment.get("freq", 0)) + 1, ()))
                    if f:
                        f0 = int(torch.randint(0, F - f + 1, ()))
                        x[b, f0:f0 + f, :] = fill
                    t = min(int(torch.randint(0, int(self.spec_augment.get("time", 0)) + 1, ())), t_real // 4)
                    if t:
                        t0 = int(torch.randint(0, t_real - t + 1, ()))
                        x[b, :, t0:t0 + t] = fill
        return x

    def extract_features(self, waveforms: torch.Tensor, lengths: torch.Tensor | None = None,
                         norm: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """Waveforms (B, T) → CNN features (B, T', C)."""
        features = self.feature_extractor(self.log_mel(waveforms, lengths, norm))  # (B, C, T')
        return features.transpose(1, 2)            # (B, T', C)

    def extract_hidden_activations(self, waveforms: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Interfaz requerida por TinyReader. Retorna hidden states del Transformer.

        Returns:
            Tensor (1, B, T', hidden_dim)  — fake-stack para compatibilidad con Reader.
        """
        features = self.extract_features(waveforms, lengths)
        features = self.post_extract_proj(features)
        features = self.pos_encoder(features)
        encoded = self.transformer(features)
        return encoded.unsqueeze(0)  # (1, B, T', D)

    def mask_hidden_activations(
        self, hidden_activations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """hidden_activations (1, B, T, D) → (1, B, T, D), lengths (B,)."""
        hidden = hidden_activations[0]  # (B, T, D)
        B, T, _ = hidden.shape
        lengths = torch.full((B,), T, dtype=torch.long, device=hidden.device)
        return hidden.unsqueeze(0), lengths

    def downsample_hidden_activations(
        self,
        hidden_activations: torch.Tensor,
        lengths: torch.Tensor,
        factor: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """No-op downsampler (CNN ya reduce temporalmente)."""
        return hidden_activations, lengths

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def frame_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """Muestras de audio → cuadros después del mel (hop 160, centrado) y de las convoluciones
        (kernel 5, paso 2, relleno 2)."""
        n = lengths // self.mel_spectrogram.hop_length + 1
        for m in self.feature_extractor:
            if isinstance(m, nn.Conv1d):
                n = (n + 2 * m.padding[0] - m.kernel_size[0]) // m.stride[0] + 1
        return n

    def forward(self, waveforms: torch.Tensor, lengths: torch.Tensor | None = None,
                norm: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            waveforms: (B, T), rellenadas con ceros al final
            lengths:   (B,) muestras reales de cada una. Si se da, el Transformer ignora el
                       relleno y el promedio es sólo sobre los cuadros reales: un fonema corto
                       en un lote de palabras largas no queda diluido en silencio.

        Returns:
            logits:  (B, num_classes)
            encoded: (B, T', hidden_dim)
        """
        pooled, encoded = self.embed(waveforms, lengths, norm)
        logits = self.classifier(pooled)
        return logits, encoded

    def embed(self, waveforms: torch.Tensor, lengths: torch.Tensor | None = None,
              norm: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Imagen auditiva de cada enunciado: el promedio (enmascarado) de la salida del Transformer,
        la entrada exacta del clasificador. Devuelve (pooled (B, D), encoded (B, T', D))."""
        features = self.extract_features(waveforms, lengths, norm)   # (B, T', C)
        features = self.post_extract_proj(features)    # (B, T', D)
        features = self.pos_encoder(features)
        if lengths is None:
            encoded = self.transformer(features)       # (B, T', D)
            pooled = encoded.mean(dim=1)               # (B, D)
        else:
            n = self.frame_lengths(lengths.to(features.device)).clamp(1, features.size(1))
            pad = torch.arange(features.size(1), device=features.device)[None, :] >= n[:, None]
            encoded = self.transformer(features, src_key_padding_mask=pad)
            keep = (~pad).unsqueeze(-1).to(encoded.dtype)
            pooled = (encoded * keep).sum(dim=1) / keep.sum(dim=1)
        return pooled, encoded


def voice_log_mel_stats(model: "TinyEars", waveforms) -> tuple[list[float], list[float]]:
    """Media y desvío por banda del log-mel de todo el audio de una voz (lista de waveforms (T,) a la
    tasa del modelo). Sin etiquetas: sirve igual para una voz nueva (normalización por hablante)."""
    with torch.no_grad():
        frames = torch.cat([torch.log(model.mel_spectrogram(w[None]) + 1e-9)[0] for w in waveforms], dim=1)
    return frames.mean(1).tolist(), (frames.std(1) + 1e-5).tolist()
