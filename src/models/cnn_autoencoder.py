"""1D Convolutional Autoencoder for feature extraction.

A network-traffic feature vector is treated as a 1-channel 1D signal. The
convolutional encoder captures *local* correlations between neighbouring
features with weight sharing (far fewer parameters than a fully-connected AE),
and its bottleneck is used as the compact latent representation that feeds the
diffusion classifier.

An optional auxiliary classification head on the bottleneck turns the model
into a *supervised* autoencoder: the latent space is shaped jointly by the
reconstruction objective and by class separability, so the extracted features
are discriminative and not only compressive.

Note: 1D convolutions assume local adjacency between features, so the column
ordering produced by preprocessing is treated as the (arbitrary but fixed)
signal axis.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_out_len(length: int, kernel: int = 3, stride: int = 2, padding: int = 1) -> int:
    return (length + 2 * padding - kernel) // stride + 1


class CNN1DAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        channels: Sequence[int] = (32, 64),
        num_classes: int = 0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        c1, c2 = channels
        self.c2 = c2

        l1 = _conv_out_len(input_dim)
        l2 = _conv_out_len(l1)
        self.l2 = l2

        # output_padding needed to recover the exact length on the way back.
        op1 = max(0, l1 - (2 * l2 - 1))
        op2 = max(0, input_dim - (2 * l1 - 1))

        self.encoder_conv = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(c1),
            nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(c2),
            nn.ReLU(),
        )
        self.enc_fc = nn.Linear(c2 * l2, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, c2 * l2)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose1d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=op1),
            nn.ReLU(),
            nn.ConvTranspose1d(c1, 1, kernel_size=3, stride=2, padding=1, output_padding=op2),
            nn.Sigmoid(),
        )
        # auxiliary head (supervised AE); unused when num_classes == 0
        self.cls_head: Optional[nn.Module] = (
            nn.Sequential(nn.ReLU(), nn.Linear(latent_dim, num_classes)) if num_classes > 0 else None
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(1)               # (B, 1, input_dim)
        h = self.encoder_conv(h)         # (B, c2, l2)
        h = h.flatten(1)                 # (B, c2 * l2)
        return self.enc_fc(h)            # (B, latent_dim)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(-1, self.c2, self.l2)
        out = self.decoder_conv(h)       # (B, 1, ~input_dim)
        if out.size(-1) != self.input_dim:  # safety net for odd dimensions
            out = F.interpolate(out, size=self.input_dim, mode="linear", align_corners=False)
        return out.squeeze(1)            # (B, input_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z
