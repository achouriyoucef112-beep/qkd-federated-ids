"""Conditional Variational Autoencoder (CVAE).

Used for data balancing: by conditioning the encoder/decoder on the class
label, we can sample new synthetic samples for any (minority) class directly
from the latent prior N(0, I). This captures the data manifold better than
SMOTE's linear interpolation and is more stable to train than a GAN.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        latent_dim: int = 32,
        hidden_dims: Sequence[int] = (256, 128),
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        h1, h2 = hidden_dims

        self.encoder = nn.Sequential(
            nn.Linear(input_dim + num_classes, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + num_classes, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
            nn.Sigmoid(),  # data is Min-Max scaled to [0, 1]
        )

    def encode(self, x: torch.Tensor, y_onehot: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([x, y_onehot], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, y_onehot: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, y_onehot], dim=1))

    def forward(self, x: torch.Tensor, y_onehot: torch.Tensor):
        mu, logvar = self.encode(x, y_onehot)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, y_onehot)
        return recon, mu, logvar


def cvae_loss(recon, x, mu, logvar, beta: float = 1.0):
    """Reconstruction (BCE) + beta * KL divergence, averaged over the batch."""
    recon_loss = F.binary_cross_entropy(recon, x, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon_loss + beta * kld) / x.size(0)
