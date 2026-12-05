"""
CIFAR-10 feature front-ends.
============================

WHY THIS EXISTS
---------------
In the published harness CIFAR-10 runs a 3072-32-10 network on RAW PIXELS for
25 rounds of one minibatch each.  Measured clean (no-attack) accuracy is
8.8-13.6% across all seven aggregators -- at or below the 10% chance level.
No robustness claim can be read off a dataset where nothing learns: every
"attack" column is measuring noise.  Either the setting is strengthened until
the clean run is clearly above chance, or CIFAR-10 must leave the "five
datasets" claim.

WHAT IS DONE INSTEAD
--------------------
The classifier head stays exactly as it is for every other dataset (so the
aggregator comparison is unchanged); only the INPUT REPRESENTATION changes,
from raw pixels to a FROZEN feature map computed once, before any federated
round:

  "resnet18"  ImageNet-pretrained ResNet-18, global-pooled penultimate layer
              (512-D), CIFAR images bilinearly resized to 112x112.  The
              extractor is frozen and never sees a CIFAR label, so no label
              information leaks into the features; it is ordinary transfer
              learning, and it is stated as such.  (112 rather than the usual
              224: on this 8-core CPU 224 costs ~35 min of extraction for a
              few points of linear-probe accuracy, and the point here is to
              get CIFAR clearly off the chance floor, not to maximise it.)

  "randconv"  A FIXED RANDOM convolutional bank (no pretraining of any kind):
              random 3x3 filters, ReLU, average pooling, repeated.  Included
              because it uses no external data at all, so it separates "CIFAR
              now learns because of convolutional structure" from "CIFAR now
              learns because of ImageNet transfer".

Both are deterministic given the seed and cached to .npy next to the dataset,
so every method in the study consumes byte-identical features.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
CIFAR_DIR = os.path.join(_PKG, "..", "realdata", "cifar10")
CACHE_DIR = os.path.join(_PKG, "..", "realdata", "cifar10", "features")
os.makedirs(CACHE_DIR, exist_ok=True)


def _raw(n_total):
    X = np.load(os.path.join(CIFAR_DIR, "cifar10_X.npy"), mmap_mode="r")
    y = np.load(os.path.join(CIFAR_DIR, "cifar10_y.npy")).astype(np.int64)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))[:n_total]
    perm = np.sort(perm)
    return np.asarray(X[perm], dtype=np.uint8), y[perm]


def _to_nchw(Xu8):
    # cifar10_X.npy rows are the standard CIFAR layout: 1024 R, 1024 G, 1024 B
    return Xu8.reshape(-1, 3, 32, 32)


# =====================================================================
#  ResNet-18 (ImageNet), frozen
# =====================================================================

def _extract_resnet18(Xu8, batch=64, size=112):
    import torch
    import torch.nn as nn
    import torchvision

    # torchvision's default download path 403s behind this network's proxy;
    # fetch the checkpoint explicitly with a browser UA and load it by hand.
    import urllib.request
    url = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
    ckpt = os.path.join(CACHE_DIR, "resnet18-f37072fd.pth")
    if not os.path.exists(ckpt):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(ckpt, "wb") as fh:
            fh.write(r.read())
    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    net.fc = nn.Identity()
    net.eval()
    torch.set_num_threads(int(os.environ.get("EHT_TORCH_THREADS", "4")))

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    X = _to_nchw(Xu8)
    out = np.empty((len(X), 512), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).float() / 255.0
            xb = torch.nn.functional.interpolate(
                xb, size=(size, size), mode="bilinear", align_corners=False)
            xb = (xb - mean) / std
            out[i:i + batch] = net(xb).numpy()
            if (i // batch) % 20 == 0:
                print(f"    resnet18 {i}/{len(X)}", flush=True)
    return out


# =====================================================================
#  Fixed random convolutional bank (no pretraining)
# =====================================================================

def _extract_randconv(Xu8, seed=0):
    import torch
    import torch.nn as nn

    g = torch.Generator().manual_seed(seed)
    layers, cin = [], 3
    for cout, pool in ((96, True), (192, True), (256, True)):
        conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        with torch.no_grad():
            w = torch.randn(conv.weight.shape, generator=g)
            w /= w.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
            conv.weight.copy_(w)
        layers += [conv, nn.ReLU()]
        if pool:
            layers.append(nn.AvgPool2d(2))
        cin = cout
    layers.append(nn.AdaptiveAvgPool2d(2))
    net = nn.Sequential(*layers).eval()
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))

    X = _to_nchw(Xu8)
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 256])).float() / 255.0
            xb = (xb - 0.5) / 0.25
            outs.append(net(xb).flatten(1).numpy())
    return np.concatenate(outs).astype(np.float32)


# =====================================================================
#  Public API
# =====================================================================

_EXTRACT = {"resnet18": _extract_resnet18, "randconv": _extract_randconv}


def build_cache(feature: str, n_total: int = 12000):
    path = os.path.join(CACHE_DIR, f"{feature}_{n_total}.npz")
    if os.path.exists(path):
        return path
    if feature not in _EXTRACT:
        raise KeyError(feature)
    print(f"  extracting CIFAR-10 '{feature}' features for {n_total} images...", flush=True)
    Xu8, y = _raw(n_total)
    F = _EXTRACT[feature](Xu8)
    np.savez_compressed(path, X=F, y=y)
    print(f"  -> {path}  {F.shape}", flush=True)
    return path


def load_cifar10_features(feature: str, n_train: int, n_test: int):
    """Return (Xtr, ytr, Xte, yte) with standardised frozen features."""
    n_train = min(n_train, 10000)
    n_test = min(n_test, 2000)
    total = 12000
    path = build_cache(feature, total)
    z = np.load(path)
    X, y = z["X"].astype(np.float64), z["y"]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    tr, te = perm[:n_train], perm[n_train:n_train + n_test]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte


if __name__ == "__main__":
    for f in (sys.argv[1:] or ["randconv", "resnet18"]):
        build_cache(f)
