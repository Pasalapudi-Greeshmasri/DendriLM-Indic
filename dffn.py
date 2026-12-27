"""Dendritic FFN via input-restricted fc1.

Standard FFN:   fc2(act(fc1(x)))
Dendritic FFN:  hidden units are split into K compartments; compartment k only sees a subset
                of input dims. fc2 then sums compartment outputs, which equals the
                sum_k W2_k * sigma(W1_k x_k) form in the paper.
Modes:
  dendritic     each compartment gets its own random input subset (fraction `keep`)
  random_sparse unstructured mask with the same expected density (control)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DendriticFC1(nn.Module):
    def __init__(self, lin: nn.Linear, K=4, keep=0.5, mode="dendritic", seed=0):
        super().__init__()
        d_out, d_in = lin.weight.shape
        self.in_features, self.out_features = d_in, d_out
        self.weight = nn.Parameter(lin.weight.data.clone())
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
        g = torch.Generator().manual_seed(seed)
        mask = torch.zeros(d_out, d_in)
        if mode == "dendritic":
            n_keep = int(d_in * keep)
            for rows in torch.arange(d_out).chunk(K):
                idx = torch.randperm(d_in, generator=g)[:n_keep]
                mask[rows[:, None], idx[None, :]] = 1.0
        elif mode == "random_sparse":
            mask = (torch.rand(d_out, d_in, generator=g) < keep).float()
        else:
            raise ValueError(mode)
        self.register_buffer("mask", mask)
        with torch.no_grad():
            self.weight.mul_(mask)  # warm start from pretrained weights, masked

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)

    def bake(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(self.weight * self.mask)
            if self.bias is not None:
                lin.bias.copy_(self.bias)
        return lin


def convert(model, mode="dendritic", K=4, keep=0.5, seed=0):
    n = 0
    for name, mod in list(model.named_modules()):
        fc1 = getattr(mod, "fc1", None)
        if isinstance(fc1, nn.Linear):
            mod.fc1 = DendriticFC1(fc1, K, keep, mode, seed + n)
            n += 1
    return n


def bake_all(model):
    """Turn masked modules back into plain nn.Linear so the model saves/quantizes normally."""
    for mod in model.modules():
        if isinstance(getattr(mod, "fc1", None), DendriticFC1):
            mod.fc1 = mod.fc1.bake()
    return model


def effective_params(model):
    tot = 0
    for m in model.modules():
        if isinstance(m, DendriticFC1):
            tot += int(m.mask.sum().item()) + (m.bias.numel() if m.bias is not None else 0)
    return tot
