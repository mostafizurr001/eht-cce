#!/usr/bin/env python3
"""
EHT-Pro on REAL MNIST -- honest federated benchmark.
====================================================

This is the real-data counterpart to benchmark_pro.py. The ONLY changes from the
synthetic harness are the data source (real MNIST, 60k x 784, downloaded from a
github mirror and verified) and the input dimension. Everything else -- the
attacks, the partition scheme, the model, the aggregators, the one-run-per-seed
discipline -- is identical, so any difference in the EHT-Pro margin is
attributable to REAL gradient geometry, which is the entire reason to run this.

Why MNIST and not synthetic: under Dirichlet(0.3), real MNIST clients hold
genuinely different digit distributions, so benign gradients disagree with each
other far more than the synthetic Gaussian clients did. That is exactly the
regime where a poisoned reference does the most damage -- and therefore the
honest test of whether the corrected-reference contribution survives contact
with real data. If the +4pp worst-case gain evaporates here, it was a synthetic
artefact and must not be reported. If it holds, it is a real result.

No result healing. Where EHT-Pro loses, it prints a loss.
"""
from __future__ import annotations
import sys, os, json, time, gzip, argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ehtf.core.entropy import (
    harmony_alignment, harmony_directional, harmony_magnitude, harmony_proximity,
)
from ehtf.core.fusion import geometric_fusion, validate_signal_matrix
from ehtf_pro.aggregate import (
    self_correcting_reference, alignment_to_reference, weighted_geometric_median,
)

# ---------------------------------------------------------------------
MNIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "realdata", "mnist")
FMNIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "realdata", "fmnist")
UNSW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "realdata", "unsw_nb")
RTIOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "realdata", "rt_iot")
CIFAR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "realdata", "cifar10")


def _imgs(p):
    with gzip.open(p, "rb") as f: b = f.read()
    n = int.from_bytes(b[4:8], "big"); r = int.from_bytes(b[8:12], "big"); c = int.from_bytes(b[12:16], "big")
    return np.frombuffer(b[16:], np.uint8).reshape(n, r * c).astype(np.float64) / 255.0

def _lbls(p):
    with gzip.open(p, "rb") as f: b = f.read()
    return np.frombuffer(b[8:], np.uint8).astype(np.int64)

def _load_tabular_dataset(dataset, n_train, n_test):
    if dataset == "unsw_nb":
        data_dir = UNSW_DIR
        train_path = os.path.join(data_dir, "train.csv")
        test_path = os.path.join(data_dir, "test.csv")
    elif dataset == "rt_iot":
        data_dir = RTIOT_DIR
        train_path = os.path.join(data_dir, "rt-iot2022.csv")
        test_path = os.path.join(data_dir, "rt-iot2022.csv")
    else:
        raise ValueError(f"unsupported tabular dataset: {dataset}")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Dataset file not found: {train_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else train_df.iloc[:0].copy()

    if dataset == "unsw_nb":
        label_col = "attack_cat"
        target_name = "attack_cat"
    else:
        label_col = "Attack_type"
        target_name = "Attack_type"

    if label_col not in train_df.columns:
        label_col = "label" if "label" in train_df.columns else None
        if label_col is None:
            raise KeyError(f"Expected a label column in {train_path}")

    train_df = train_df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    test_df = test_df.sample(frac=1.0, random_state=1).reset_index(drop=True)

    train_y = train_df[label_col].astype(str)
    test_y = test_df[label_col].astype(str)

    cat_cols = [c for c in train_df.columns if c not in {label_col, target_name} and (train_df[c].dtype == "object" or isinstance(train_df[c].dtype, pd.CategoricalDtype))]
    num_cols = [c for c in train_df.columns if c not in {label_col, target_name} and c not in cat_cols]

    if cat_cols:
        combined_cat = pd.concat([train_df[cat_cols], test_df[cat_cols]], ignore_index=True)
        encoded_cat = pd.get_dummies(combined_cat, dummy_na=False)
        train_cat = encoded_cat.iloc[:len(train_df)].to_numpy(dtype=np.float64)
        test_cat = encoded_cat.iloc[len(train_df):].to_numpy(dtype=np.float64)
    else:
        train_cat = np.empty((len(train_df), 0), dtype=np.float64)
        test_cat = np.empty((len(test_df), 0), dtype=np.float64)

    if num_cols:
        train_num = train_df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        test_num = test_df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    else:
        train_num = np.empty((len(train_df), 0), dtype=np.float64)
        test_num = np.empty((len(test_df), 0), dtype=np.float64)

    Xtr = np.concatenate([train_num, train_cat], axis=1)
    Xte = np.concatenate([test_num, test_cat], axis=1)

    if Xtr.shape[1] == 0:
        raise ValueError(f"No numeric features extracted for dataset {dataset}")

    # Impute NaNs (from coerced non-numeric cells) with per-column TRAIN means,
    # then replace any residual non-finite values with 0. Done before scaling so
    # gradients are always finite -- the engine deliberately refuses to sanitise
    # NaN gradients, so cleaning must happen at the data layer.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        col_mean = np.nanmean(Xtr, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    tr_nan = ~np.isfinite(Xtr); Xtr[tr_nan] = np.take(col_mean, np.where(tr_nan)[1])
    te_nan = ~np.isfinite(Xte); Xte[te_nan] = np.take(col_mean, np.where(te_nan)[1])
    Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
    Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)

    if len(train_y) > n_train:
        Xtr, train_y = Xtr[:n_train], train_y.iloc[:n_train]
    if len(test_y) > n_test:
        Xte, test_y = Xte[:n_test], test_y.iloc[:n_test]

    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    ytr = train_y.astype(str).to_numpy(dtype=object)
    yte = test_y.astype(str).to_numpy(dtype=object)
    return Xtr, ytr, Xte, yte


def load_data(dataset="mnist", n_train=18000, n_test=3000):
    if dataset in {"mnist", "fmnist"}:
        d = {"mnist": MNIST_DIR, "fmnist": FMNIST_DIR}[dataset]
        Xtr = _imgs(os.path.join(d, "train-images-idx3-ubyte.gz"))[:n_train]
        ytr = _lbls(os.path.join(d, "train-labels-idx1-ubyte.gz"))[:n_train]
        Xte = _imgs(os.path.join(d, "t10k-images-idx3-ubyte.gz"))[:n_test]
        yte = _lbls(os.path.join(d, "t10k-labels-idx1-ubyte.gz"))[:n_test]
        mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
        return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte
    if dataset == "cifar10":
        return _load_cifar10(n_train, n_test)
    if dataset in {"unsw_nb", "rt_iot"}:
        return _load_tabular_dataset(dataset, n_train, n_test)
    raise KeyError(dataset)


def _load_cifar10(n_train, n_test):
    xp = os.path.join(CIFAR_DIR, "cifar10_X.npy")
    yp = os.path.join(CIFAR_DIR, "cifar10_y.npy")
    if not os.path.exists(xp):
        raise FileNotFoundError(
            "CIFAR-10 not found. Run: python download_data.py cifar10")
    # CIFAR is high-dimensional (3072 raw pixels); cap the working-set size so the
    # federated run stays within modest memory. Applied to all methods equally.
    n_train = min(n_train, 8000)
    n_test = min(n_test, 2000)
    # Load as uint8 (0.18 GB for full set) and subset BEFORE converting to
    # float64 (which would be 1.4 GB for the full array) to keep memory modest.
    X_u8 = np.load(xp, mmap_mode="r")
    y = np.load(yp).astype(np.int64)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X_u8))
    tr_idx = perm[:n_train]
    te_idx = perm[n_train:n_train + n_test]
    Xtr = np.asarray(X_u8[np.sort(tr_idx)], dtype=np.float64) / 255.0
    Xte = np.asarray(X_u8[np.sort(te_idx)], dtype=np.float64) / 255.0
    ytr = y[np.sort(tr_idx)]
    yte = y[np.sort(te_idx)]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte

def load_mnist(n_train=18000, n_test=3000):
    return load_data("mnist", n_train, n_test)

# ---- config (mirrors synthetic harness; only N_FEATURES differs) ----
N_CLASSES, N_FEATURES = 10, 784
K_CLIENTS, N_ROUNDS, HIDDEN, DIRICHLET_A = 20, 25, 128, 0.3
DEFAULT_N_CLASSES = 10
BYZ_RATE, BATCH, LR = 0.30, 64, 0.3
ATTACKS = ["none", "sign_flip", "scale", "ipm", "alie", "minmax"]
EHT_WEIGHTS = {"align": 2.0, "dir": 1.0, "mag": 1.0, "prox": 3.0}
EHT_DELTA = 0.05


def dirichlet_partition(X, y, K, alpha, seed):
    r = np.random.default_rng(seed)
    idx = [[] for _ in range(K)]
    classes = np.unique(y)
    for c in classes:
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
        i = np.array(i) if len(i) > 5 else np.arange(min(20, len(X)))
        out.append((X[i], y[i]))
    return out


def _hidden_for(n_features):
    """Adaptive hidden width. Keeps the gradient dimension bounded so very
    high-dimensional inputs (e.g. CIFAR-10's 3072 raw pixels) do not blow up
    memory. Applied identically to every method, so it privileges none.
    Gradient dim ~= n_features*HIDDEN, capped near MNIST's scale (~100k)."""
    if n_features <= 800:      # mnist/fmnist (784) and tabular
        return HIDDEN          # 128
    if n_features <= 1600:
        return 64
    return 32                  # cifar10 (3072) -> grad dim ~= 98k, MNIST-scale


def init_model(rng, n_features, n_classes):
    h = _hidden_for(n_features)
    return [rng.normal(0, np.sqrt(2 / n_features), (n_features, h)), np.zeros(h),
            rng.normal(0, np.sqrt(2 / h), (h, n_classes)), np.zeros(n_classes)]

def forward(P, X):
    W1, b1, W2, b2 = P
    a1 = np.maximum(X @ W1 + b1, 0)
    z = a1 @ W2 + b2; z = z - z.max(1, keepdims=True)
    e = np.exp(z); return e / e.sum(1, keepdims=True)

def gradient(P, X, y):
    W1, b1, W2, b2 = P
    z1 = X @ W1 + b1; a1 = np.maximum(z1, 0)
    z2 = a1 @ W2 + b2; z2 = z2 - z2.max(1, keepdims=True)
    e = np.exp(z2); p = e / e.sum(1, keepdims=True)
    n = len(X); dz2 = p.copy(); dz2[np.arange(n), y] -= 1; dz2 /= n
    da1 = (dz2 @ W2.T) * (z1 > 0)
    return np.concatenate([(X.T @ da1).ravel(), da1.sum(0), (a1.T @ dz2).ravel(), dz2.sum(0)])

# ---- baseline aggregators (verbatim) --------------------------------
def agg_fedavg(G, f): return G.mean(0)
def agg_median(G, f): return np.median(G, axis=0)
def _krum_scores(G, f):
    K = len(G); n_sel = max(1, K - f - 2)
    sq = np.sum(G ** 2, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (G @ G.T); np.fill_diagonal(D2, np.inf)
    return np.array([float(np.sort(D2[i][np.isfinite(D2[i])])[:n_sel].sum()) for i in range(K)])
def agg_krum(G, f): return G[int(np.argmin(_krum_scores(G, f)))]
def agg_multikrum(G, f):
    s = _krum_scores(G, f); return G[np.argsort(s)[: len(G) - f]].mean(0)
def agg_trimmed(G, f):
    K = len(G); t = max(1, int(0.2 * K)); return np.sort(G, axis=0)[t: K - t].mean(0)

# ---- EHT trust variants ---------------------------------------------
def _trust(G, f, corrected):
    K = len(G); Gl = [G[i] for i in range(K)]
    if corrected:
        ref, _ = self_correcting_reference(Gl, f); align = alignment_to_reference(Gl, ref)
    else:
        align = harmony_alignment(Gl)
    sig = {"align": align, "dir": harmony_directional(Gl),
           "mag": harmony_magnitude(Gl), "prox": harmony_proximity(Gl, f)}
    names, M = validate_signal_matrix(sig, K)
    w = np.array([EHT_WEIGHTS[n] for n in names])
    return geometric_fusion(M, weights=w, delta=EHT_DELTA)


def _trust_clip(G, fused, cf=2.0):
    norms = np.linalg.norm(G, axis=1); medn = float(np.median(norms))
    if medn < 1e-12: return G
    Gc = G.copy()
    for i in range(len(G)):
        thr = cf * medn * max(float(fused[i]), 0.1); n = float(norms[i])
        if n > thr: Gc[i] = G[i] * (thr / n)
    return Gc

def _agg(G, f, corrected, geom):
    tau = _trust(G, f, corrected); Gc = _trust_clip(G, tau)
    keep = np.argsort(tau)[::-1][: len(G) - f]; Gk, wk = Gc[keep], tau[keep]
    if geom: return weighted_geometric_median(Gk, wk)
    wk = wk / wk.sum(); return (wk[:, None] * Gk).sum(0)

# EHT-CCE is served by the CANONICAL engine (ehtf_pro/engine.py), not a private
# reimplementation. Verified byte-identical to the reference logic (test_engine.py).
# This guarantees the class that is documented/tested is the class that produces
# the published numbers -- no drift between paper, tests, and results.
from ehtf_pro.engine import EHTCCEEngine, EHTCCEConfig

def agg_eht_cce(G, f):
    eng = EHTCCEEngine(len(G), EHTCCEConfig(n_byzantine=f))
    return eng.aggregate([G[i] for i in range(len(G))])

def agg_eht_v3(G, f):  return _agg(G, f, corrected=False, geom=False)
def agg_eht_pro(G, f): return _agg(G, f, corrected=True,  geom=False)

METHODS = {"FedAvg": agg_fedavg, "Median": agg_median, "Krum": agg_krum,
           "MultiKrum": agg_multikrum, "TrimmedMean": agg_trimmed,
           "EHT-v3": agg_eht_v3, "EHT-CCE": agg_eht_cce}


def _macro_metrics(y_true, y_pred, n_classes):
    """
    Confusion-matrix-based macro metrics. Returns dict with accuracy, precision,
    f1, sensitivity (recall/TPR), specificity (TNR), all in [0,1], macro-averaged
    over classes so they are meaningful under the class imbalance of the network
    datasets. Macro (not micro) averaging is used because it weights rare attack
    classes equally with common ones -- the security-relevant behaviour.
    """
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    total = cm.sum()
    acc = np.trace(cm) / total if total else 0.0

    precs, recs, specs, f1s = [], [], [], []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        support = cm[c, :].sum()
        if support == 0:
            continue  # class absent from test set -> skip (don't dilute macro avg)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0            # sensitivity / TPR
        spec = tn / (tn + fp) if (tn + fp) else 0.0            # specificity / TNR
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        precs.append(prec); recs.append(rec); specs.append(spec); f1s.append(f1)

    return {
        "accuracy": float(acc),
        "precision": float(np.mean(precs)) if precs else 0.0,
        "f1": float(np.mean(f1s)) if f1s else 0.0,
        "sensitivity": float(np.mean(recs)) if recs else 0.0,
        "specificity": float(np.mean(specs)) if specs else 0.0,
    }


def run_one_metrics(attack, seed, method, data):
    """Like run_one but returns the full metric dict (macro accuracy, precision,
    f1, sensitivity, specificity) computed on the held-out test set."""
    X, y, Xte, yte = data
    classes = np.unique(y)
    mapping = {cls: i for i, cls in enumerate(classes)}
    y_idx = np.array([mapping[v] for v in y], dtype=np.int64)
    # test labels may include classes unseen in train -> map those to a sentinel
    yte_idx = np.array([mapping.get(v, -1) for v in yte], dtype=np.int64)
    keep = yte_idx >= 0
    Xte, yte_idx = Xte[keep], yte_idx[keep]

    parts = dirichlet_partition(X, y_idx, K_CLIENTS, DIRICHLET_A, seed)
    rng = np.random.default_rng(seed + 7)
    f = int(BYZ_RATE * K_CLIENTS)
    mal = set(rng.choice(K_CLIENTS, f, replace=False).tolist())
    P = init_model(rng, X.shape[1], len(classes)); fn = METHODS[method]
    for rd in range(N_ROUNDS):
        G, benign = [], []
        for k in range(K_CLIENTS):
            Xk, yk = parts[k]
            bi = np.random.default_rng(rd * 97 + k + seed).choice(len(Xk), min(BATCH, len(Xk)), replace=False)
            g = gradient(P, Xk[bi], yk[bi])
            if k not in mal: benign.append(g)
            G.append(g)
        B = np.stack(benign); mu, sd = B.mean(0), B.std(0)
        for k in mal:
            if attack == "sign_flip": G[k] = -G[k] * 5.0
            elif attack == "scale":   G[k] = G[k] * 25.0
            elif attack == "ipm":     G[k] = -2.0 * mu
            elif attack == "alie":    G[k] = mu - 1.5 * sd
            elif attack == "minmax":  G[k] = mu - 3.0 * sd
        agg = fn(np.stack(G), f)
        o = 0
        for arr in P:
            arr -= LR * agg[o: o + arr.size].reshape(arr.shape); o += arr.size
    y_pred = forward(P, Xte).argmax(1)
    return _macro_metrics(yte_idx, y_pred, len(classes))


def run_one(attack, seed, method, data):
    return run_one_metrics(attack, seed, method, data)["accuracy"]


def main(n_seeds=5, methods=None, append=False):
    data = load_mnist()
    names = methods or list(METHODS)
    res = json.load(open("results_mnist.json")) if append and os.path.exists("results_mnist.json") else {}
    print(f"\n  REAL MNIST | K={K_CLIENTS} | Dirichlet({DIRICHLET_A}) | "
          f"{int(BYZ_RATE*100)}% Byz | {N_ROUNDS} rounds | {n_seeds} seeds\n")
    t0 = time.time()
    for m in names:
        res[m] = {}
        for a in ATTACKS:
            accs = [run_one(a, s, m, data) * 100 for s in range(n_seeds)]
            res[m][a] = [float(np.mean(accs)), float(np.std(accs)), float(np.min(accs))]
        json.dump(res, open("results_mnist.json", "w"), indent=2)
        print(f"  [{time.time()-t0:5.0f}s] {m}: " +
              " ".join(f"{a}={res[m][a][0]:.1f}" for a in ATTACKS), flush=True)
    print("\n  -> results_mnist.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--methods", type=str, default="")
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    mm = a.methods.split(",") if a.methods else None
    main(a.seeds, mm, a.append)
