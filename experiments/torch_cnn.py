"""
Convolutional model setting.
============================

CORRECTION TO THE PREMISE
-------------------------
The published harness does NOT use a linear model: `benchmark_mnist.init_model`
builds a one-hidden-layer ReLU network (784-128-10 on MNIST, gradient dimension
101,770).  So "the result may be specific to linear gradients" is already
answered by the existing runs.  What is NOT yet answered is whether it is
specific to FULLY-CONNECTED gradients, whose coordinates are exchangeable in a
way convolutional ones are not: a conv layer's gradient is a sum over spatial
positions, which correlates coordinates and could plausibly raise the honest
pairwise cosine -- exactly the quantity CCE's absolute dead-zone depends on.

This module therefore adds a genuine small CNN, keeping the federated protocol
byte-identical (one minibatch gradient per client per round, same partition,
same attacks, same aggregators).  Only the gradient-producing model changes.

The parameters stay canonical as NUMPY arrays so the aggregators are handed the
same flat vector type as everywhere else; torch is used only to produce the
gradient.  The learning rate for this setting is chosen ONCE on the clean
(no-attack) run and applied identically to every aggregator.
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np


class ParamSet(list):
    """A list of numpy parameter arrays that remembers how to be differentiated."""
    kind = "mlp"
    shape_in = None


_MODULE_CACHE = {}


def _build(n_features: int, n_classes: int, seed: int = 0):
    import torch
    import torch.nn as nn

    key = (n_features, n_classes)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]

    if n_features == 784:
        chw = (1, 28, 28)
        body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        head_in = 32 * 7 * 7
    elif n_features == 3072:
        chw = (3, 32, 32)
        body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        head_in = 128 * 4 * 4
    else:
        raise ValueError(f"no CNN defined for input dimension {n_features}")

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = body
            self.fc = nn.Linear(head_in, n_classes)

        def forward(self, x):
            x = x.view(-1, *chw)
            return self.fc(self.body(x).flatten(1))

    torch.manual_seed(seed)
    net = Net()
    net.train()
    torch.set_num_threads(1)
    _MODULE_CACHE[key] = (net, chw)
    return _MODULE_CACHE[key]


def init_cnn(rng, n_features, n_classes) -> ParamSet:
    import torch
    net, chw = _build(n_features, n_classes)
    # Re-initialise from the run's own rng so seeds differ across runs exactly
    # as they do for the numpy models.
    ps = []
    with torch.no_grad():
        for p in net.parameters():
            if p.dim() > 1:
                fan_in = int(np.prod(p.shape[1:]))
                v = rng.normal(0, np.sqrt(2.0 / fan_in), tuple(p.shape))
            else:
                v = np.zeros(tuple(p.shape))
            ps.append(v.astype(np.float64))
    out = ParamSet(ps)
    out.kind = "cnn"
    out.shape_in = (n_features, n_classes)
    return out


def _load(P: ParamSet):
    import torch
    net, chw = _build(*P.shape_in)
    with torch.no_grad():
        for p, v in zip(net.parameters(), P):
            p.copy_(torch.from_numpy(np.ascontiguousarray(v)).to(p.dtype))
    return net


def cnn_forward(P: ParamSet, X) -> np.ndarray:
    import torch
    net = _load(P)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 512])).float()
            out.append(torch.softmax(net(xb), dim=1).numpy())
    return np.concatenate(out)


def cnn_gradient(P: ParamSet, X, y) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    net = _load(P)
    net.zero_grad(set_to_none=True)
    xb = torch.from_numpy(np.ascontiguousarray(X)).float()
    yb = torch.from_numpy(np.ascontiguousarray(y)).long()
    loss = F.cross_entropy(net(xb), yb)
    loss.backward()
    return np.concatenate([p.grad.detach().numpy().astype(np.float64).ravel()
                           for p in net.parameters()])
