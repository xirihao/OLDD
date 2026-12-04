"""Nested DM with per-level image perturbations and global loss-ratio DWA."""

import time

import numpy as np
import torch

from augment import DSA_STRATEGY, DiffAugment

IPC_LEVELS = (1, 10, 50)
DWA_TEMPERATURE = 6.0
IPC_PRIOR = {1: 1.0, 10: 10.0, 50: 50.0}


def ipc_levels(ipc):
    if ipc not in IPC_LEVELS:
        raise ValueError("ipc must be 1, 10, or 50")
    return tuple(k for k in IPC_LEVELS if k <= ipc)


def paired_augmentation(real, synthetic, param, reproducible=False):
    seed = (int(np.random.randint(0, 100000)) if reproducible
            else int(time.time() * 1000) % 100000)
    return (DiffAugment(real, DSA_STRATEGY, seed=seed, param=param),
            DiffAugment(synthetic, DSA_STRATEGY, seed=seed, param=param))


def perturbed_losses(embed, real, synthetic, levels, rho):
    """Each prefix has its own detached, L2-normalized image perturbation."""
    mean_real = embed(real).detach().mean(dim=0)
    cumulative = embed(synthetic).cumsum(dim=0)
    losses = {}
    for k in levels:
        loss = ((mean_real - cumulative[k - 1] / k) ** 2).sum()
        gradient = torch.autograd.grad(loss, synthetic, retain_graph=True)[0]
        norm = torch.norm(gradient)
        epsilon = (torch.zeros_like(synthetic) if norm.item() == 0
                   else rho * gradient / (norm + 1e-12))
        perturbed = synthetic + epsilon.detach()
        mean_perturbed = embed(perturbed).cumsum(dim=0)[k - 1] / k
        losses[k] = ((mean_real - mean_perturbed) ** 2).sum()
    return losses


def dwa_weights(current, previous, levels):
    ratios = {
        k: current[k] / previous[k]
        if previous.get(k) is not None and previous[k] > 1e-8 else 1.0
        for k in levels
    }
    # The common DWA factor m / sum(exp(...)) cancels after normalization.
    logits = np.array([ratios[k] / DWA_TEMPERATURE for k in levels], dtype=np.float64)
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite perturbed-loss ratios.")
    scores = np.array([IPC_PRIOR[k] for k in levels]) * np.exp(logits - logits.max())
    weights = scores / scores.sum()
    return dict(zip(levels, weights.tolist())), ratios


def distill_step(image_syn, sample_real, net, optimizer, args, previous, aug_param):
    """Two class passes followed by one optimizer step over the entire image set."""
    levels = ipc_levels(args.ipc)
    num_classes = image_syn.shape[0] // args.ipc
    net.train()
    net.requires_grad_(False)
    current = {k: 0.0 for k in levels}

    def class_losses(class_index):
        real = sample_real(class_index, args.batch_real)
        synthetic = image_syn[class_index * args.ipc:(class_index + 1) * args.ipc]
        real, synthetic = paired_augmentation(
            real, synthetic, aug_param, reproducible=args.seed is not None
        )
        return perturbed_losses(net.embed, real, synthetic, levels, args.img_rho)

    # Pass 1: estimate class-averaged perturbed losses for a single global DWA.
    for class_index in range(num_classes):
        losses = class_losses(class_index)
        for k in levels:
            current[k] += losses[k].item()
        del losses
    current = {k: value / num_classes for k, value in current.items()}
    if not all(np.isfinite(value) for value in current.values()):
        raise FloatingPointError("Non-finite perturbed DM loss.")
    weights, ratios = dwa_weights(current, previous, levels)

    # Pass 2: independently resample/reaugment, then sum the weighted losses.
    loss = image_syn.new_zeros(())
    for class_index in range(num_classes):
        losses = class_losses(class_index)
        class_loss = image_syn.new_zeros(())
        for k in levels:
            class_loss = class_loss + weights[k] * losses[k]
        loss = loss + class_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return current, weights, ratios, loss.item() / num_classes
