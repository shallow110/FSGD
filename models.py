from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _mlp(in_dim: int, hidden: int, layers: int, out_dim: int) -> nn.Sequential:
    blocks = []
    current = in_dim
    for _ in range(layers):
        blocks += [nn.Linear(current, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        current = hidden
    blocks.append(nn.Linear(current, out_dim))
    return nn.Sequential(*blocks)


class FunctionalSurrogate(nn.Module):
    def __init__(self, input_dim: int, response_dim: int = 6, hidden: int = 256, layers: int = 3):
        super().__init__()
        self.backbone = _mlp(input_dim, hidden, layers, hidden)
        self.response = nn.Linear(hidden, response_dim)
        self.feasible = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.response(h), self.feasible(h).squeeze(-1)


class FunctionStructuredCVAE(nn.Module):
    def __init__(self, condition_dim: int, design_dim: int, function_dim: int = 6,
                 preserve_latent: int = 8, changing_latent: int = 4, hidden: int = 256, layers: int = 3,
                 preserve_rank: int = 8, changing_rank: int = 3):
        super().__init__()
        self.preserve_latent = preserve_latent
        self.changing_latent = changing_latent
        self.encoder = _mlp(condition_dim + design_dim + function_dim, hidden, layers, hidden)
        self.mu_p = nn.Linear(hidden, preserve_latent)
        self.logvar_p = nn.Linear(hidden, preserve_latent)
        self.mu_c = nn.Linear(hidden, changing_latent)
        self.logvar_c = nn.Linear(hidden, changing_latent)
        self.base_decoder = _mlp(condition_dim + function_dim, hidden, layers, hidden)
        self.p_decoder = _mlp(condition_dim + function_dim + preserve_latent, hidden, layers, hidden)
        self.c_decoder = _mlp(condition_dim + function_dim + changing_latent, hidden, layers, hidden)
        self.base_head = nn.Linear(hidden, design_dim)
        self.p_coeff = nn.Linear(hidden, preserve_rank)
        self.c_coeff = nn.Linear(hidden, changing_rank)
        self.p_scale = nn.Parameter(torch.tensor(-2.0))
        self.c_scale = nn.Parameter(torch.tensor(-2.0))

    @staticmethod
    def _sample(mu: torch.Tensor, logvar: torch.Tensor, stochastic: bool = True) -> torch.Tensor:
        if not stochastic:
            return mu
        return mu + torch.exp(0.5 * logvar).clamp(max=10.0) * torch.randn_like(mu)

    def encode(self, condition: torch.Tensor, design: torch.Tensor, function: torch.Tensor):
        h = self.encoder(torch.cat([condition, design, function], dim=-1))
        return self.mu_p(h), self.logvar_p(h), self.mu_c(h), self.logvar_c(h)

    def decode(self, condition: torch.Tensor, function: torch.Tensor, z_p: torch.Tensor, z_c: torch.Tensor,
               preserve_basis: torch.Tensor, changing_basis: torch.Tensor) -> torch.Tensor:
        context = torch.cat([condition, function], dim=-1)
        base_h = self.base_decoder(context)
        p_h = self.p_decoder(torch.cat([context, z_p], dim=-1))
        c_h = self.c_decoder(torch.cat([context, z_c], dim=-1))
        base = torch.sigmoid(self.base_head(base_h)).clamp(1e-4, 1.0 - 1e-4)
        p_coeff = self.p_coeff(p_h)
        c_coeff = self.c_coeff(c_h)
        delta_p = torch.einsum("bdk,bk->bd", preserve_basis, p_coeff)
        delta_c = torch.einsum("bdk,bk->bd", changing_basis, c_coeff)
        logits = torch.logit(base) + torch.exp(self.p_scale) * delta_p + torch.exp(self.c_scale) * delta_c
        return torch.sigmoid(logits)

    def forward(self, condition: torch.Tensor, design: torch.Tensor, function: torch.Tensor,
                preserve_basis: torch.Tensor, changing_basis: torch.Tensor, stochastic: bool = True):
        mu_p, logvar_p, mu_c, logvar_c = self.encode(condition, design, function)
        z_p = self._sample(mu_p, logvar_p, stochastic)
        z_c = self._sample(mu_c, logvar_c, stochastic)
        design_hat = self.decode(condition, function, z_p, z_c, preserve_basis, changing_basis)
        return design_hat, (mu_p, logvar_p, mu_c, logvar_c, z_p)


def kl_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.mean(torch.exp(logvar) + mu.square() - 1.0 - logvar)


def geometry_loss(design: torch.Tensor, design_hat: torch.Tensor, preserve_basis: torch.Tensor,
                  changing_basis: torch.Tensor) -> torch.Tensor:
    residual = design_hat - design
    p = torch.einsum("bdk,bd->bk", preserve_basis, residual)
    c = torch.einsum("bdk,bd->bk", changing_basis, residual)
    reconstructed = torch.einsum("bdk,bk->bd", preserve_basis, p) + torch.einsum("bdk,bk->bd", changing_basis, c)
    return F.mse_loss(residual, reconstructed.detach())
