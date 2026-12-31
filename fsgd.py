from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from geometry import training_references, select_targets, standardize
from models import (FunctionStructuredCVAE, FunctionalSurrogate, LatentProposal,
                    NeuralFunctionalFrame, geometry_loss, kl_normal, projector_loss)


def train(model, objective, rows, epochs, batch_size, lr, monitor=None, patience=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        order = rows[torch.randperm(len(rows), device=rows.device)]
        losses = []
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch)
            loss.backward()
            limit = 0.5 if monitor is None else 5.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            value = (torch.stack(losses).mean() if monitor is None else objective(monitor)).item()
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite monitoring loss")
        if value < best:
            best, best_epoch = value, epoch
            state = deepcopy(model.state_dict())
        elif patience is not None and epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    model.requires_grad_(False)


def learn_geometry(c, x, z, neighbors, references, epochs):
    frame = NeuralFunctionalFrame(c.size(1), x.size(1)).to(x.device)
    anchors = torch.cat((c, x, z), dim=1)

    def predict(rows):
        other = neighbors[rows]
        return frame(anchors[rows], x[other] - x[rows, None], z[other] - z[rows, None])

    def objective(rows):
        bp, bc = predict(rows)
        return projector_loss(bp, references[0][rows]) + projector_loss(bc, references[1][rows])

    order = torch.randperm(len(x), device=x.device)
    cut = int(0.9 * len(x))
    train(frame, objective, order[:cut], epochs, 512, 8e-4, order[cut:])
    with torch.no_grad():
        batches = torch.arange(len(x), device=x.device).split(512)
        return tuple(torch.cat(parts) for parts in zip(*(predict(rows) for rows in batches)))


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


def propose(proposal, model, surrogate, c, z, bp, bc, fixed):
    latent = proposal(torch.cat((c, z), dim=1))
    batch, count, _ = latent.shape
    condition = c.repeat_interleave(count, dim=0)
    target = z.repeat_interleave(count, dim=0)
    zp, zc = latent.flatten(0, 1).split((8, 4), dim=1)
    designs = model.decode(condition, target, zp, zc,
                           bp.repeat_interleave(count, dim=0), bc.repeat_interleave(count, dim=0))
    if fixed:
        designs = designs.clone()
    for column, value in fixed.items():
        designs[:, column] = value
    prediction, logits = surrogate(torch.cat((condition, designs), dim=1))
    distance = torch.linalg.vector_norm(prediction - target, dim=1)
    return (designs.view(batch, count, -1), distance.view(batch, count),
            logits.view(batch, count), prediction.mean(1).view(batch, count), latent)


def proposal_loss(distance, logits, latent):
    match = -0.05 * torch.logsumexp(-distance / 0.05, dim=1)
    feasibility = F.softplus(-logits).min(dim=1).values
    similarity = torch.exp(-torch.cdist(latent, latent)).mean()
    return (match + 0.25 * feasibility).mean() + 0.01 * similarity


@torch.no_grad()
def generate(proposal, model, surrogate, c, z, bp, bc, targets, fixed):
    designs, distance, logits, quality, _ = propose(
        proposal, model, surrogate, c[targets], z[targets], bp[targets], bc[targets], fixed)
    probability = logits.sigmoid()
    score = distance + 2 * (1 - probability) + 0.1 * quality
    best = (torch.arange(len(targets), device=c.device), score.argmin(dim=1))
    return dict(target_indices=targets, designs=designs[best].cpu().numpy(),
                scores=score[best].cpu().numpy(), distances=distance[best].cpu().numpy(),
                probabilities=probability[best].cpu().numpy())


def run(conditions, designs, responses, feasible, *, fixed=None, seed=0,
        device="cpu", frame_epochs=30, surrogate_epochs=100, generator_epochs=100,
        proposal_epochs=15):
    c, x, y, labels = [np.asarray(a, dtype=np.float64)
                       for a in (conditions, designs, responses, feasible)]
    if c.ndim != 2 or x.ndim != 2 or not c.shape[1] or not x.shape[1]:
        raise ValueError("Conditions and designs must be nonempty matrices")
    n = len(c)
    if n < 33 or x.shape[1] < 11 or len(x) != n or y.shape != (n, 6) or labels.shape != (n,):
        raise ValueError("Expected aligned arrays (N,C), (N,D), (N,6), (N,) with N >= 33 and D >= 11")
    if not all(np.isfinite(a).all() for a in (c, x, y, labels)):
        raise ValueError("Inputs must be finite")
    if min(c.min(), x.min(), y.min()) < 0 or max(c.max(), x.max()) > 1:
        raise ValueError("Expected unit-scaled inputs and nonnegative responses")
    if not np.isin(labels, [0, 1]).all() or min(frame_epochs, surrogate_epochs, generator_epochs, proposal_epochs) < 1:
        raise ValueError("Expected binary labels and positive epoch counts")
    fixed = {} if fixed is None else fixed
    for column, value in fixed.items():
        if not isinstance(column, int) or not 0 <= column < x.shape[1] or not 0 <= value <= 1:
            raise ValueError("Invalid fixed design coordinate")
    z = standardize(y)
    targets = select_targets(z, y[:, -1], labels)
    ref_p, ref_c, indices = training_references(x.astype(np.float32), z)
    neighbors = torch.as_tensor(indices, device=device)
    c, x, z, labels, ref_p, ref_c = [torch.as_tensor(a, dtype=torch.float32, device=device)
                                   for a in (c, x, z, labels, ref_p, ref_c)]
    torch.manual_seed(seed)
    bp, bc = learn_geometry(c, x, z, neighbors, (ref_p, ref_c), frame_epochs)
    del ref_p, ref_c
    partner = neighbors[:, 0]
    rows = torch.arange(n, device=device)
    surrogate = FunctionalSurrogate(c.shape[1] + x.shape[1]).to(device)
    inputs = torch.cat((c, x), dim=1)

    def surrogate_objective(rows):
        prediction, logits = surrogate(inputs[rows])
        return (F.smooth_l1_loss(prediction, z[rows])
                + F.binary_cross_entropy_with_logits(logits, labels[rows]))

    train(surrogate, surrogate_objective, rows, surrogate_epochs, 2048, 1e-3,
          torch.randperm(n, device=device)[:4096], patience=5)
    model = FunctionStructuredCVAE(c.shape[1], x.shape[1]).to(device)

    def generator_objective(rows):
        return generator_loss(model, surrogate, c, x, z, bp, bc, partner, rows)

    train(model, generator_objective, rows, generator_epochs, 2048, 5e-4,
          torch.randperm(n, device=device)[:4096], patience=5)
    proposal = LatentProposal(c.shape[1]).to(device)

    def proposal_objective(rows):
        _, distance, logits, _, latent = propose(
            proposal, model, surrogate, c[rows], z[rows], bp[rows], bc[rows], fixed)
        return proposal_loss(distance, logits, latent)

    train(proposal, proposal_objective, rows, proposal_epochs, 256, 1e-5)
    return generate(proposal, model, surrogate, c, z, bp, bc, targets, fixed)
