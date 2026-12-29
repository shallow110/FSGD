from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from geometry import local_geometry, select_targets, standardize
from models import FunctionStructuredCVAE, FunctionalSurrogate, geometry_loss, kl_normal


def train(model, objective, n, seed, epochs, patience, lr):
    device = next(model.parameters()).device
    monitor = torch.as_tensor(np.random.default_rng(seed).permutation(n)[:4096], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for rows in torch.randperm(n, device=device).split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(rows)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = objective(monitor).item()
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite monitoring loss")
        if value < best:
            best, best_epoch = value, epoch
            state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    model.requires_grad_(False)


def generator_loss(model, surrogate, c, x, z, bp, bc, partner, rows):
    condition, design, target = c[rows], x[rows], z[rows]
    preserving, changing = bp[rows], bc[rows]
    generated, stats = model(condition, design, target, preserving, changing, stochastic=model.training)
    prediction, logits = surrogate(torch.cat((condition, generated), dim=1))
    reconstruction = F.smooth_l1_loss(generated, design)
    response = F.mse_loss(prediction, target)
    if not model.training:
        return reconstruction + response
    mu_p, logvar_p, mu_c, logvar_c, latent = stats
    with torch.no_grad():
        other = partner[rows]
        neighbor_mean = model.encode(c[other], x[other], z[other])[2]
    feasibility = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
    kl = kl_normal(mu_p, logvar_p) + kl_normal(mu_c, logvar_c)
    geometry = geometry_loss(design, generated, preserving, changing)
    neighbor = F.smooth_l1_loss(mu_c, neighbor_mean)
    diversity = latent.std(dim=0, unbiased=len(rows) > 1).mean()
    return (reconstruction + 3 * response + feasibility + 0.002 * kl
            + 0.2 * (geometry + neighbor) - 0.01 * diversity)


@torch.no_grad()
def generate(model, surrogate, c, z, bp, bc, targets, fixed, seed):
    rng = np.random.default_rng(seed)
    results = []
    for i in targets:
        condition = c[i].expand(64, -1)
        target = z[i].expand(64, -1)
        zp = c.new_tensor(rng.normal(0, 1, (64, model.preserve_latent)))
        zc = c.new_tensor(rng.normal(0, 0.1, (64, model.changing_latent)))
        candidates = model.decode(condition, target, zp, zc,
                                  bp[i].expand(64, -1, -1), bc[i].expand(64, -1, -1))
        for column, value in fixed.items():
            candidates[:, column] = value
        prediction, logits = surrogate(torch.cat((condition, candidates), dim=1))
        probability = logits.sigmoid()
        distance = torch.linalg.vector_norm(prediction - target, dim=1)
        score = distance + 2 * (1 - probability) + 0.1 * prediction.mean(1)
        best = score.argmin()
        results.append(torch.cat((candidates[best], torch.stack(
            (score[best], distance[best], probability[best])))))
    output = torch.stack(results).cpu().numpy()
    return dict(target_indices=targets, designs=output[:, :-3], scores=output[:, -3],
                distances=output[:, -2], probabilities=output[:, -1])


def run(conditions, designs, responses, feasible, *, fixed=None, seed=0,
        device="cpu", surrogate_epochs=40, generator_epochs=80):
    c, x, y, labels = [np.asarray(a, dtype=np.float64)
                       for a in (conditions, designs, responses, feasible)]
    if c.ndim != 2 or x.ndim != 2 or not c.shape[1] or not x.shape[1]:
        raise ValueError("Conditions and designs must be nonempty matrices")
    n = len(c)
    if n < 4 or len(x) != n or y.shape != (n, 6) or labels.shape != (n,):
        raise ValueError("Expected aligned arrays (N,C), (N,D), (N,6), (N,) with N >= 4")
    if not all(np.isfinite(a).all() for a in (c, x, y, labels)):
        raise ValueError("Inputs must be finite")
    if min(c.min(), x.min(), y.min()) < 0 or max(c.max(), x.max()) > 1:
        raise ValueError("Expected unit-scaled inputs and nonnegative responses")
    if not np.isin(labels, [0, 1]).all() or min(surrogate_epochs, generator_epochs) < 1:
        raise ValueError("Expected binary labels and positive epoch counts")
    fixed = {} if fixed is None else fixed
    for column, value in fixed.items():
        if not isinstance(column, int) or not 0 <= column < x.shape[1] or not 0 <= value <= 1:
            raise ValueError("Invalid fixed design coordinate")
    z = standardize(y)
    targets = select_targets(z, y[:, -1], labels)
    bp, bc, partner = local_geometry(x.astype(np.float32), z)
    partner = torch.as_tensor(partner, device=device)
    c, x, z, labels, bp, bc = [torch.as_tensor(a, dtype=torch.float32, device=device)
                               for a in (c, x, z, labels, bp, bc)]
    torch.manual_seed(seed)
    surrogate = FunctionalSurrogate(c.shape[1] + x.shape[1]).to(device)
    inputs = torch.cat((c, x), dim=1)

    def surrogate_objective(rows):
        prediction, logits = surrogate(inputs[rows])
        return (F.smooth_l1_loss(prediction, z[rows])
                + F.binary_cross_entropy_with_logits(logits, labels[rows]))

    train(surrogate, surrogate_objective, n, seed + 71, surrogate_epochs, 8, 1e-3)
    model = FunctionStructuredCVAE(c.shape[1], x.shape[1]).to(device)

    def generator_objective(rows):
        return generator_loss(model, surrogate, c, x, z, bp, bc, partner, rows)

    train(model, generator_objective, n, seed + 101, generator_epochs, 12, 5e-4)
    return generate(model, surrogate, c, z, bp, bc, targets, fixed, seed + 401)
