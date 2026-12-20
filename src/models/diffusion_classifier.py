"""Diffusion-trained classifier.

A denoising-diffusion forward process corrupts the feature vector with
Gaussian noise at a randomly sampled timestep; the network is trained (with a
time embedding) to predict the class label from the *noisy* input. This yields
a noise-robust classifier that integrates cleanly with FedAvg using a standard
cross-entropy objective.

It only borrows the forward process (Ho et al., 2020): there is no reverse
process, no noise prediction and no generation, unlike a generative "diffusion
classifier" (Li et al., 2023) or CARD (Han et al., 2022). With T = 100 and
beta_end = 0.002 the data keep about 90 % of their variance at t = T, so this is
a mild, noise-level-aware augmentation and never reaches N(0, I).

Architecture (v2):
  * input projection -> ``depth`` pre-norm residual MLP blocks -> classifier head
  * the timestep embedding conditions every block through FiLM
    (feature-wise scale & shift), so the network knows how noisy its input is
  * dropout inside each block for regularisation

Multi-task supervision (optional): an auxiliary head predicts the
fine-grained attack category (e.g. ToN-IoT ``type``) from the same
representation. The category is a *training target only* (never an input);
it shapes the latent space so that rare / subtle attack families are
separated from normal traffic. Detection uses the binary head.

Training (v2):
  * a fraction ``clean_prob`` of every batch is kept clean (t = 0) and the rest
    is diffused at t ~ U[1, T). The clean branch anchors clean-input accuracy,
    the diffused branch acts as a curriculum of noise augmentations that
    regularises the decision boundary (noise robustness).

At inference time we evaluate on the clean input (``eval_timestep = 0``).

``noise`` selects the training corruption for the ablation study: "diffusion"
(above), "gaussian" (one fixed sigma, no signal scaling, no timestep given to the
network, same mean variance and same noisy share of the batch) or "none".
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device).float() / max(half, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class FiLMResBlock(nn.Module):
    """Pre-norm residual MLP block conditioned on the time embedding (FiLM)."""

    def __init__(self, dim: int, temb_dim: int, dropout: float = 0.1, expansion: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.film = nn.Linear(temb_dim, 2 * dim)
        self.fc1 = nn.Linear(dim, expansion * dim)
        self.fc2 = nn.Linear(expansion * dim, dim)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(temb).chunk(2, dim=1)
        x = self.norm(h) * (1.0 + scale) + shift
        x = self.fc2(self.drop(F.silu(self.fc1(x))))
        return h + self.drop(x)


class DiffusionClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        timesteps: int = 100,
        hidden: int = 256,
        time_emb_dim: int = 64,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        eval_timestep: int = 0,
        depth: int = 3,
        dropout: float = 0.1,
        clean_prob: float = 0.5,
        num_aux_classes: int = 0,
        noise: str = "diffusion",
    ) -> None:
        super().__init__()
        if noise not in ("diffusion", "gaussian", "none"):
            raise ValueError(f"Unknown noise: {noise!r} (diffusion | gaussian | none)")
        self.noise = noise
        self.timesteps = timesteps
        self.num_classes = num_classes
        self.eval_timestep = eval_timestep
        self.clean_prob = clean_prob

        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("sqrt_abar", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_abar", torch.sqrt(1.0 - alpha_bar))
        # noise="gaussian": one fixed sigma with the same mean variance as the schedule over t ~ U[1, T)
        self.gaussian_sigma = float(torch.sqrt((1.0 - alpha_bar)[1:].mean())) if timesteps > 1 else 0.0

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.inp = nn.Linear(input_dim, hidden)
        self.blocks = nn.ModuleList(
            [FiLMResBlock(hidden, time_emb_dim, dropout) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, num_classes)
        # auxiliary head: fine-grained attack category (training-time multi-task
        # supervision only; inference uses the detection head)
        self.aux_head = nn.Linear(hidden, num_aux_classes) if num_aux_classes > 0 else None
        # Hierarchical inference (binary task + auxiliary head): the attack
        # probability is the blend of the detection head and of the category
        # head's "not normal" mass. ``head_blend`` = 0 -> detection head only.
        # It is a non-trainable setting chosen on the validation split.
        self.head_blend: float = 0.0
        self.aux_normal_index: int = -1

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward diffusion: x_t = sqrt(abar) * x0 + sqrt(1 - abar) * noise."""
        return (
            self.sqrt_abar[t].unsqueeze(1) * x0
            + self.sqrt_one_minus_abar[t].unsqueeze(1) * noise
        )

    def _features(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_mlp(t)
        h = self.inp(xt)
        for blk in self.blocks:
            h = blk(h, temb)
        return self.norm_out(h)

    def forward(self, x0: torch.Tensor, t: Optional[torch.Tensor] = None,
                return_aux: bool = False):
        if self.training and self.noise != "diffusion":
            # Ablation controls: same network and budget, but the noise level is not
            # scheduled and the network is never told about it (t = 0 everywhere).
            b = x0.size(0)
            t = torch.zeros(b, device=x0.device, dtype=torch.long)
            xt = x0
            if self.noise == "gaussian":
                noisy = torch.rand(b, device=x0.device) >= self.clean_prob
                xt = x0 + self.gaussian_sigma * noisy.unsqueeze(1) * torch.randn_like(x0)
        elif self.training:
            b = x0.size(0)
            t = torch.randint(1, max(self.timesteps, 2), (b,), device=x0.device)
            clean = torch.rand(b, device=x0.device) < self.clean_prob
            t = torch.where(clean, torch.zeros_like(t), t)
            xt = self.q_sample(x0, t, torch.randn_like(x0))
            xt = torch.where(clean.unsqueeze(1), x0, xt)
        else:
            if t is None:
                t = torch.full(
                    (x0.size(0),), self.eval_timestep, device=x0.device, dtype=torch.long
                )
            # Noise the input iff the *actual* evaluation timestep is > 0, so an
            # explicitly passed ``t`` behaves consistently with its embedding.
            if t.numel() > 0 and int(t.max()) > 0:
                xt = self.q_sample(x0, t, torch.randn_like(x0))
            else:
                xt = x0
        h = self._features(xt, t)
        logits = self.head(h)
        if return_aux:
            return logits, (self.aux_head(h) if self.aux_head is not None else None)
        if (not self.training and self.head_blend > 0 and self.aux_head is not None
                and self.num_classes == 2 and self.aux_normal_index >= 0):
            p_bin = torch.softmax(logits, dim=1)
            p_norm = torch.softmax(self.aux_head(h), dim=1)[:, self.aux_normal_index:self.aux_normal_index + 1]
            p_aux = torch.cat([p_norm, 1.0 - p_norm], dim=1)
            p = (1.0 - self.head_blend) * p_bin + self.head_blend * p_aux
            return torch.log(p.clamp_min(1e-12))   # log-probabilities act as logits
        return logits
