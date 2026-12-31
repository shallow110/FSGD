import torch
from torch import nn
import torch.nn.functional as F


def _mlp(in_dim, hidden, layers, out_dim):
    blocks = []
    current = in_dim
    for _ in range(layers):
        blocks += [nn.Linear(current, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        current = hidden
    blocks.append(nn.Linear(current, out_dim))
    return nn.Sequential(*blocks)


class FunctionalSurrogate(nn.Module):
    def __init__(self, input_dim, response_dim=6, hidden=256, layers=3):
        super().__init__()
        self.backbone = _mlp(input_dim, hidden, layers, hidden)
        self.response = nn.Linear(hidden, response_dim)
        self.feasible = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.backbone(x)
        return self.response(h), self.feasible(h).squeeze(-1)


class FunctionStructuredCVAE(nn.Module):
    def __init__(self, condition_dim, design_dim, function_dim=6,
                 preserve_latent=8, changing_latent=4, hidden=256, layers=3,
                 preserve_rank=8, changing_rank=3):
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
    def _sample(mu, logvar, stochastic=True):
        if not stochastic:
            return mu
        return mu + torch.exp(0.5 * logvar).clamp(max=10.0) * torch.randn_like(mu)

    def encode(self, condition, design, function):
        h = self.encoder(torch.cat([condition, design, function], dim=-1))
        return self.mu_p(h), self.logvar_p(h), self.mu_c(h), self.logvar_c(h)

    def decode(self, condition, function, z_p, z_c,
               preserve_basis, changing_basis):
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

    def forward(self, condition, design, function,
                preserve_basis, changing_basis, stochastic=True):
        mu_p, logvar_p, mu_c, logvar_c = self.encode(condition, design, function)
        z_p = self._sample(mu_p, logvar_p, stochastic)
        z_c = self._sample(mu_c, logvar_c, stochastic)
        design_hat = self.decode(condition, function, z_p, z_c, preserve_basis, changing_basis)
        return design_hat, (mu_p, logvar_p, mu_c, logvar_c, z_p)


def kl_normal(mu, logvar):
    return 0.5 * torch.mean(torch.exp(logvar) + mu.square() - 1.0 - logvar)


def geometry_loss(design, design_hat, preserve_basis,
                  changing_basis):
    residual = design_hat - design
    p = torch.einsum("bdk,bd->bk", preserve_basis, residual)
    c = torch.einsum("bdk,bd->bk", changing_basis, residual)
    reconstructed = torch.einsum("bdk,bk->bd", preserve_basis, p) + torch.einsum("bdk,bk->bd", changing_basis, c)
    return F.mse_loss(residual, reconstructed.detach())


class NeuralFunctionalFrame(nn.Module):
    def __init__(self, condition_dim, design_dim):
        super().__init__()
        if design_dim < 11:
            raise ValueError("Eleven independent directions require at least 11 design coordinates")
        self.design_dim = design_dim
        self.anchor_encoder = _mlp(condition_dim + design_dim + 6, 128, 2, 128)
        self.neighbour_encoder = _mlp(design_dim + 6, 128, 2, 128)
        self.fusion = _mlp(256, 128, 2, design_dim * 11)

    def forward(self, anchor, dx, dz):
        context = self.neighbour_encoder(torch.cat((dx, dz), dim=-1)).mean(dim=1)
        features = torch.cat((self.anchor_encoder(anchor), context), dim=-1)
        raw = self.fusion(features).reshape(-1, self.design_dim, 11)
        columns = []
        for vector in raw.unbind(dim=2):
            for previous in columns:
                vector = vector - (vector * previous).sum(1, keepdim=True) * previous
            columns.append(F.normalize(vector, dim=1, eps=1e-5))
        return torch.stack(columns[:8], dim=2), torch.stack(columns[8:], dim=2)


def projector_loss(basis, reference):
    return F.mse_loss(basis @ basis.transpose(1, 2), reference @ reference.transpose(1, 2))


class LatentProposal(nn.Module):
    def __init__(self, condition_dim):
        super().__init__()
        self.net = _mlp(condition_dim + 6, 256, 2, 16 * 12)

    def forward(self, context):
        return 3 * self.net(context).reshape(-1, 16, 12).tanh()
