"""
Shared experimental protocol for the EHT-CCE evaluation study.
==============================================================

ONE protocol object drives every experiment in this package, so an ablation
row, a non-IID sweep point and an adaptive-attack row are all produced by the
same code path with only the named field changed.  Nothing is re-implemented
per experiment.

The defaults reproduce the published setting exactly:
    K=20 clients, Dirichlet(0.3), 30% Byzantine, 25 rounds, batch 64, lr 0.3,
    one-hidden-layer ReLU network (784-128-10 on MNIST), single run per seed.

Instrumentation added here (and absent from the original harness):
  * per-round per-client trust scores and the ground-truth malicious mask,
    so CCE can be scored as a DETECTOR (ROC-AUC / precision / recall);
  * per-round honest-only pairwise cosine statistics, so the "honest clients
    never exceed cosine 0.6" premise can be measured rather than asserted;
  * clean-round false-positive accounting.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from experiments.fastmath import patch as _patch_fastmath
_patch_fastmath()

import benchmark_mnist as bm   # data loading + model + baseline aggregators


# =====================================================================
#  Protocol
# =====================================================================

@dataclass
class Protocol:
    dataset: str = "mnist"
    K: int = 20
    rounds: int = 25
    alpha: float = 0.3            # Dirichlet concentration
    iid: bool = False
    byz_rate: float = 0.30        # fraction of clients that are malicious
    n_attackers: Optional[int] = None   # overrides byz_rate when set
    f_assumed: Optional[int] = None     # what the DEFENCE assumes; default=true
    batch: int = 64
    lr: float = 0.3
    n_train: int = 18000
    n_test: int = 3000
    model: str = "mlp"            # "mlp" (published) | "linear" | "cnn"
    hidden: Optional[int] = None
    feature: str = "raw"          # cifar10 only: "raw" | "randconv" | "resnet18"
    attack: str = "none"
    attack_params: dict = field(default_factory=dict)
    seed: int = 0

    def true_f(self) -> int:
        if self.n_attackers is not None:
            return int(self.n_attackers)
        return int(round(self.byz_rate * self.K))

    def assumed_f(self) -> int:
        return int(self.f_assumed) if self.f_assumed is not None else self.true_f()


# =====================================================================
#  Data
# =====================================================================

_DATA_CACHE: Dict[tuple, tuple] = {}
_CACHE_DIR = os.path.join(_PKG, "results_exp", "_datacache")


def _atomic_save(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    np.save(tmp, arr)
    os.replace(tmp + ".npy" if not tmp.endswith(".npy") else tmp, path)


def get_data(dataset: str, n_train: int, n_test: int, feature: str = "raw"):
    """Load a dataset as (X, y_idx, Xte, yte_idx, C).

    The standardised arrays are materialised ONCE to .npy and then opened
    read-only with mmap in every worker.  On this 8 GB machine a private copy
    per worker (113 MB for MNIST, twice over once the partition is built) was
    the binding constraint on parallelism; sharing the page cache removes it
    without changing a single number -- the bytes are identical, only the
    ownership changes.
    """
    key = (dataset, n_train, n_test, feature)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    _DATA_CACHE.clear()

    tag = f"{dataset}_{feature}_{n_train}_{n_test}"
    paths = {n: os.path.join(_CACHE_DIR, f"{tag}_{n}.npy")
             for n in ("X", "y", "Xte", "yte")}
    if not all(os.path.exists(v) for v in paths.values()):
        if dataset == "cifar10" and feature != "raw":
            from experiments.cifar_features import load_cifar10_features
            d = load_cifar10_features(feature, n_train, n_test)
        else:
            d = bm.load_data(dataset, n_train, n_test)
        X, y, Xte, yte = d
        classes = np.unique(y)
        mapping = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([mapping[v] for v in y], dtype=np.int64)
        yte_idx = np.array([mapping.get(v, -1) for v in yte], dtype=np.int64)
        keep = yte_idx >= 0
        for n, arr in (("X", np.ascontiguousarray(X, dtype=np.float64)),
                       ("y", y_idx),
                       ("Xte", np.ascontiguousarray(Xte[keep], dtype=np.float64)),
                       ("yte", yte_idx[keep])):
            _atomic_save(paths[n], arr)

    X = np.load(paths["X"], mmap_mode="r")
    y = np.load(paths["y"])
    Xte = np.load(paths["Xte"], mmap_mode="r")
    yte = np.load(paths["yte"])
    out = (X, y, Xte, yte, int(y.max()) + 1)
    _DATA_CACHE[key] = out
    return out


def dirichlet_partition_idx(y, K, alpha, seed, n):
    """Index-only form of benchmark_mnist.dirichlet_partition.

    Same rng draws, same splits, same fallback -- it returns the INDICES the
    published function would have used to slice X, instead of the slices
    themselves.  Storing indices rather than copies keeps a worker's footprint
    at one dataset instead of two.  `test_partition_equiv` asserts the two
    agree element-for-element.
    """
    r = np.random.default_rng(seed)
    idx = [[] for _ in range(K)]
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        if len(ci) == 0:
            continue
        r.shuffle(ci)
        p = r.dirichlet([alpha] * K)
        cuts = (np.cumsum(p) * len(ci)).astype(int)[:-1]
        for k, part in enumerate(np.split(ci, cuts)):
            idx[k] += part.tolist()
    out = []
    for i in idx:
        i = np.array(i) if len(i) > 5 else np.arange(min(20, n))
        out.append(np.asarray(i, dtype=np.int64))
    return out


def partition(X, y, K, alpha, seed, iid=False):
    """Dirichlet label-skew partition as INDEX arrays; `iid` splits uniformly."""
    if iid:
        r = np.random.default_rng(seed)
        return [np.asarray(p, dtype=np.int64)
                for p in np.array_split(r.permutation(len(X)), K)]
    return dirichlet_partition_idx(y, K, alpha, seed, len(X))


# =====================================================================
#  Model
# =====================================================================

def init_model(rng, n_features, n_classes, kind="mlp", hidden=None):
    if kind == "cnn":
        from experiments.torch_cnn import init_cnn
        return init_cnn(rng, n_features, n_classes)
    if kind == "linear":
        return [rng.normal(0, np.sqrt(1.0 / n_features), (n_features, n_classes)),
                np.zeros(n_classes)]
    h = hidden if hidden is not None else bm._hidden_for(n_features)
    return [rng.normal(0, np.sqrt(2 / n_features), (n_features, h)), np.zeros(h),
            rng.normal(0, np.sqrt(2 / h), (h, n_classes)), np.zeros(n_classes)]


def forward(P, X):
    if getattr(P, "kind", "") == "cnn":
        from experiments.torch_cnn import cnn_forward
        return cnn_forward(P, X)
    if len(P) == 2:
        W, b = P
        z = X @ W + b
    else:
        W1, b1, W2, b2 = P
        a1 = np.maximum(X @ W1 + b1, 0)
        z = a1 @ W2 + b2
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def gradient(P, X, y):
    if getattr(P, "kind", "") == "cnn":
        from experiments.torch_cnn import cnn_gradient
        return cnn_gradient(P, X, y)
    if len(P) == 2:
        W, b = P
        z = X @ W + b
        z = z - z.max(1, keepdims=True)
        e = np.exp(z); p = e / e.sum(1, keepdims=True)
        n = len(X); dz = p.copy(); dz[np.arange(n), y] -= 1; dz /= n
        return np.concatenate([(X.T @ dz).ravel(), dz.sum(0)])
    return bm.gradient(P, X, y)


# =====================================================================
#  Attacks
# =====================================================================

def _orthonormal_noise(v_hat, m, rng):
    """m unit vectors, each orthogonal to v_hat and mutually near-orthogonal."""
    d = v_hat.shape[0]
    N = rng.normal(0, 1, (m, d))
    N -= np.outer(N @ v_hat, v_hat)                 # project out v_hat
    N /= (np.linalg.norm(N, axis=1, keepdims=True) + 1e-30)
    return N


def apply_attack(G, mal, attack, mu, sd, rng, params, benign_norm, defence_info):
    """Mutate the malicious rows of G in place. `mal` is a sorted index array.

    `defence_info` carries what a threshold-aware adversary is allowed to know
    (cce_dead, cce_full, f_assumed).  Attacks that do not use it ignore it.
    """
    m = len(mal)
    if m == 0 or attack == "none":
        return G

    # ---- published attacks (verbatim semantics from benchmark_mnist.py) ----
    if attack == "sign_flip":
        for k in mal:
            G[k] = -G[k] * 5.0
        return G
    if attack == "scale":
        for k in mal:
            G[k] = G[k] * 25.0
        return G
    if attack == "ipm":
        for k in mal:
            G[k] = -2.0 * mu
        return G
    if attack == "alie":
        for k in mal:
            G[k] = mu - 1.5 * sd
        return G
    if attack == "minmax":
        for k in mal:
            G[k] = mu - 3.0 * sd
        return G

    # ---- adaptive attacks introduced by this study ----
    if attack == "cosine_cap":
        # Share the malicious component, add INDEPENDENT ORTHOGONAL noise so the
        # attackers' pairwise cosine lands just under the CCE dead-zone while the
        # shared component still sums coherently across the clique.  With
        # g_k = N(sqrt(c) v_hat + sqrt(1-c) n_k) and n_k mutually orthogonal and
        # orthogonal to v_hat, cos(g_i,g_j) = c exactly, while the mean of the
        # clique retains sqrt(c) of the malicious direction.
        c = float(params.get("target_cos", 0.65))
        base = params.get("base", "alie")
        v = (mu - 1.5 * sd) if base == "alie" else (-2.0 * mu)
        vn = np.linalg.norm(v)
        if vn < 1e-12:
            return G
        v_hat = v / vn
        N = _orthonormal_noise(v_hat, m, rng)
        scale = float(params.get("norm", benign_norm))
        a, b = np.sqrt(c), np.sqrt(max(1.0 - c, 0.0))
        for i, k in enumerate(mal):
            G[k] = scale * (a * v_hat + b * N[i])
        return G

    if attack == "split_clique":
        # Break the clique into `n_cliques` sub-cliques, each internally
        # identical but separated by angle `theta` from the shared malicious
        # direction, so no client has f-1 close peers.  Cross-clique cosine is
        # cos^2(theta); within-clique cosine is 1.
        nc = int(params.get("n_cliques", 3))
        theta = float(params.get("theta_deg", 45.0)) * np.pi / 180.0
        base = params.get("base", "alie")
        v = (mu - 1.5 * sd) if base == "alie" else (-2.0 * mu)
        vn = np.linalg.norm(v)
        if vn < 1e-12:
            return G
        v_hat = v / vn
        nc = max(1, min(nc, m))
        E = _orthonormal_noise(v_hat, nc, rng)
        scale = float(params.get("norm", benign_norm))
        groups = np.array_split(np.arange(m), nc)
        for gi, grp in enumerate(groups):
            direction = scale * (np.cos(theta) * v_hat + np.sin(theta) * E[gi])
            for j in grp:
                G[mal[j]] = direction
        return G

    if attack in ("threshold_aware", "threshold_aware_oracle"):
        # The adversary knows DEAD, FULL and the assumed f.  It caps the clique
        # cosine just under DEAD, matches the benign median norm so the
        # magnitude signal stays silent, and picks the largest ALIE offset that
        # keeps every malicious update inside the benign distance envelope
        # (the min-max feasibility test of Shejwalkar & Houmansadr, 2021).
        #
        # `threshold_aware_oracle` is the stronger version: rather than capping
        # against the PUBLISHED constant DEAD (0.70), an adversary that also
        # knows the recalibration MECHANISM (Section "Recalibrating the
        # dead-zone") computes this round's actual effective threshold and
        # caps just under THAT.  It approximates the round statistic from the
        # honest stack alone (median/MAD are dominated by the honest majority
        # whenever f < K/2, so this is a close, cheap stand-in for the true
        # full-round statistic the defence itself would compute) and reduces
        # exactly to `threshold_aware` whenever the defence is not running the
        # adaptive rule (defence_info then carries no "thr" key).
        dead = float(defence_info.get("cce_dead", 0.70))
        if attack == "threshold_aware_oracle" and defence_info.get("thr") == "adaptive":
            from experiments.aggregators import clique_coherence
            B = params["benign_stack"]
            nB = np.linalg.norm(B, axis=1, keepdims=True)
            nB = np.where(nB < 1e-12, 1.0, nB)
            Ub = B / nB
            f_assumed = int(defence_info.get("f_assumed", m))
            coh_mode = defence_info.get("coh_mode", "mean")
            coh_b = clique_coherence(Ub, f_assumed, coh_mode)
            med = float(np.median(coh_b))
            mad = 1.4826 * float(np.median(np.abs(coh_b - med)))
            kappa = float(defence_info.get("kappa", 6.0))
            floor = float(defence_info.get("floor", 0.30))
            margin_d = float(defence_info.get("margin", 0.25))
            ceiling = float(defence_info.get("ceiling", 0.98))
            dead = float(np.clip(med + max(kappa * mad, margin_d), floor, ceiling))
        margin = float(params.get("margin", 0.03))
        c = max(0.0, min(dead - margin, 0.999))
        B = params["benign_stack"]
        dmax = float(np.max(np.linalg.norm(B - mu, axis=1)))
        chosen = mu - 1.5 * sd
        for z in params.get("z_grid", (3.0, 2.5, 2.0, 1.5, 1.0, 0.5)):
            cand = mu - z * sd
            if np.linalg.norm(cand - mu) <= dmax:
                chosen = cand
                break
        vn = np.linalg.norm(chosen)
        if vn < 1e-12:
            return G
        v_hat = chosen / vn
        N = _orthonormal_noise(v_hat, m, rng)
        scale = float(benign_norm)
        a, b = np.sqrt(c), np.sqrt(max(1.0 - c, 0.0))
        for i, k in enumerate(mal):
            G[k] = scale * (a * v_hat + b * N[i])
        return G

    raise KeyError(f"unknown attack: {attack}")


ADAPTIVE_ATTACKS = ("cosine_cap", "split_clique", "threshold_aware",
                    "threshold_aware_oracle")
PUBLISHED_ATTACKS = ("none", "sign_flip", "scale", "ipm", "alie", "minmax")


# =====================================================================
#  Diagnostics collected during a run
# =====================================================================

@dataclass
class RunDiag:
    """Everything the detector / heterogeneity analyses need, accumulated."""
    trust: List[np.ndarray] = field(default_factory=list)       # fused trust
    cce: List[np.ndarray] = field(default_factory=list)         # CCE signal
    coh: List[np.ndarray] = field(default_factory=list)         # clique coherence
    flagged: List[np.ndarray] = field(default_factory=list)     # excluded by gate
    honest_cos: List[np.ndarray] = field(default_factory=list)  # honest pairwise cos
    honest_coh: List[np.ndarray] = field(default_factory=list)  # honest clique coh
    honest_maxcos: List[np.ndarray] = field(default_factory=list)  # honest top-1 cos

    def stack(self, name):
        v = getattr(self, name)
        return np.concatenate([np.asarray(x).ravel() for x in v]) if v else np.array([])


def pairwise_cos(G):
    n = np.linalg.norm(G, axis=1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    U = G / n
    return U @ U.T


# =====================================================================
#  The federated run
# =====================================================================

def run(proto: Protocol, method: str, collect: bool = True) -> dict:
    """Execute one federated run and return metrics + diagnostics."""
    from experiments.aggregators import make_aggregator
    X, y, Xte, yte, n_classes = get_data(
        proto.dataset, proto.n_train, proto.n_test, proto.feature)

    parts = partition(X, y, proto.K, proto.alpha, proto.seed, iid=proto.iid)
    rng = np.random.default_rng(proto.seed + 7)
    f_true = proto.true_f()
    f_def = max(1, proto.assumed_f())
    mal = (np.sort(rng.choice(proto.K, f_true, replace=False))
           if f_true > 0 else np.array([], dtype=int))
    mal_set = set(mal.tolist())

    P = init_model(rng, X.shape[1], n_classes, proto.model, proto.hidden)
    agg = make_aggregator(method, proto.K, f_def, proto)

    # FLTrust is the one method that needs server-side state: a small clean
    # root dataset the server owns.  Held out of NO client (drawn from the
    # train pool), and declared in the results as an extra assumption.
    root = None
    if hasattr(agg, "set_server_state"):
        rr = np.random.default_rng(1234 + proto.seed)
        ridx = rr.choice(len(X), min(100, len(X)), replace=False)
        root = (X[ridx], y[ridx])

    diag = RunDiag()
    attack_rng = np.random.default_rng(proto.seed * 131 + 17)

    for rd in range(proto.rounds):
        G, benign = [], []
        for k in range(proto.K):
            ik = parts[k]
            bi = np.random.default_rng(rd * 97 + k + proto.seed).choice(
                len(ik), min(proto.batch, len(ik)), replace=False)
            sel = ik[bi]
            g = gradient(P, X[sel], y[sel])
            if k not in mal_set:
                benign.append(g)
            G.append(g)
        G = np.stack(G)
        B = np.stack(benign)
        mu, sd = B.mean(0), B.std(0)
        benign_norm = float(np.median(np.linalg.norm(B, axis=1)))

        if collect and len(benign) >= 2:
            Sb = pairwise_cos(B)
            iu = np.triu_indices(len(B), 1)
            diag.honest_cos.append(Sb[iu].astype(np.float32))
            np.fill_diagonal(Sb, -np.inf)
            topk = max(1, min(f_def - 1, len(B) - 1))
            diag.honest_coh.append(
                np.sort(Sb, axis=1)[:, -topk:].mean(axis=1).astype(np.float32))
            diag.honest_maxcos.append(Sb.max(axis=1).astype(np.float32))

        if f_true > 0 and proto.attack != "none":
            params = dict(proto.attack_params)
            params["benign_stack"] = B
            apply_attack(G, mal, proto.attack, mu, sd, attack_rng, params,
                         benign_norm, agg.defence_info())

        if root is not None:
            agg.set_server_state(P, root)
        upd = agg.aggregate(G)

        if collect:
            info = agg.last_info()
            for key in ("trust", "cce", "coh", "flagged"):
                if info.get(key) is not None:
                    getattr(diag, key).append(np.asarray(info[key]))

        o = 0
        for arr in P:
            arr -= proto.lr * upd[o: o + arr.size].reshape(arr.shape)
            o += arr.size

    y_pred = forward(P, Xte).argmax(1)
    m = bm._macro_metrics(yte, y_pred, n_classes)
    m["malicious"] = mal.tolist()
    m["f_true"] = f_true
    m["f_assumed"] = f_def
    if collect:
        m["diag"] = diag
    return m
