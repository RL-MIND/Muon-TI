"""Single-device Muon with auxiliary AdamW, adapted from KellerJordan/Muon."""

import math

import torch


def muon_update(grad, momentum):
    """Nesterov momentum followed by five quintic Newton–Schulz steps."""
    beta = 0.95
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp(momentum, beta)
    # The patch convolution is a matrix with one row per output channel.
    x = update.flatten(1).bfloat16()
    rows, cols = x.shape
    if rows > cols:
        x = x.T
    x = x / (x.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    if rows > cols:
        x = x.T
    x *= math.sqrt(max(1, rows / cols))
    return x.reshape_as(grad)


def adam_update(grad, state):
    """Bias-corrected Adam direction for the auxiliary parameters."""
    if not state:
        state["first"] = torch.zeros_like(grad)
        state["second"] = torch.zeros_like(grad)
        state["step"] = 0
    state["step"] += 1
    step = state["step"]
    beta1, beta2 = 0.9, 0.95
    first = state["first"].lerp_(grad, 1 - beta1)
    second = state["second"].lerp_(grad.square(), 1 - beta2)
    return (first / (1 - beta1**step)) / ((second / (1 - beta2**step)).sqrt() + 1e-10)


class MuonWithAuxAdamW(torch.optim.Optimizer):
    """Fixed optimizer assignment for the CLIP visual encoder."""

    def __init__(self, visual, method="nonlinear", muon_lr=1e-4):
        matrices, auxiliary = [], []
        for name, p in visual.named_parameters():
            if not p.requires_grad:
                continue
            # The TTA runs optimized all matrix parameters in the linearized
            # parameter list, including the 2D positional embedding.
            if p.ndim >= 2 and (method == "tta" or "embedding" not in name):
                matrices.append(p)
            else:
                auxiliary.append(p)
        groups = [
            dict(params=matrices, use_muon=True, lr=muon_lr),
            dict(params=auxiliary, use_muon=False, lr=1e-5),
        ]
        super().__init__(groups, dict(weight_decay=0.1))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if group["use_muon"]:
                    if not state:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum"])
                else:
                    update = adam_update(p.grad, state)
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update, alpha=-lr)
