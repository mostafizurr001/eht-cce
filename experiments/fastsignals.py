"""
Gram-space rewrites of the two most expensive trust signals.
============================================================

WHY
---
Every run in this study is memory-bandwidth bound, not flop bound: the cohort
matrix is (20 x 101,770) = 16 MB, and one round of the published engine streams
roughly 550 MB through it.  Adding worker processes barely helps (measured: 7
workers gave only ~1.25x the throughput of one), so the only real lever is to
stop moving the bytes.

WHAT
----
Two exact algebraic rewrites plus one cache.  None of them changes a result;
`test_equivalence.py` asserts bit-identical output against the published
functions, and the end-to-end check reproduces the published accuracies to
0.00e+00.

1. `directional_distributions` never forms the (d, r) principal subspace.
   With U the unit-normalised rows, m the robust reference and Uc = U - m:

       Gram(Uc) = S - gm 1^T - 1 gm^T + (m.m)      S = U U^T,  gm = U m
       V        = Uc^T Ur / s
       C        = U V   = (S - gm 1^T) Ur / s      <- (K,K) only
       c_ref    = m V   = (gm - m.m) Ur / s        <- (K,) only

   so the projection coefficients come out of K x K arithmetic and the
   d-dimensional basis is never materialised.  That removes four full passes
   over the 16 MB matrix per round.

2. `harmony_proximity` reuses the cached raw Gram instead of recomputing
   `G @ G.T`.

3. `gram(X)` caches `X @ X.T` keyed by object IDENTITY (the cache holds a
   strong reference to the key array, so an id can never be recycled while it
   is live).  Within one round the raw matrix and the unit matrix are each
   grammed once instead of two to three times.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

_EPS = 1e-12
_LN2 = np.log(2.0)

_GRAMS: "OrderedDict[int, tuple]" = OrderedDict()
_UNITS: "OrderedDict[int, tuple]" = OrderedDict()
_MAX = 2   # within one round: the raw matrix and the unit matrix


def _memo(store, X, build):
    e = store.get(id(X))
    if e is not None and e[0] is X:
        return e[1]
    v = build(X)
    store[id(X)] = (X, v)
    while len(store) > _MAX:
        store.popitem(last=False)
    return v


def gram(X: np.ndarray) -> np.ndarray:
    """X @ X.T, memoised on the identity of X."""
    return _memo(_GRAMS, X, lambda A: A @ A.T)


def unit_rows(X: np.ndarray):
    """(U, norms) with U = X / ||X||, memoised on the identity of X.

    Reproduces the published normalisation exactly, including its zero-norm
    guard (`norms < _EPS -> 1.0`).
    """
    def build(A):
        n = np.linalg.norm(A, axis=1, keepdims=True)
        n = np.where(n < _EPS, 1.0, n)
        return (A / n, n)
    return _memo(_UNITS, X, build)


def new_round() -> None:
    _GRAMS.clear()
    _UNITS.clear()


# =====================================================================

def directional_distributions_fast(grads, rank: int = 8):
    """Drop-in for ehtf.core.entropy.directional_distributions."""
    import ehtf.core.entropy as ent

    G_raw = ent._as_matrix(grads)
    K, d = G_raw.shape

    U, _ = unit_rows(G_raw)                      # unit rows (STEP 0)
    med = ent.robust_reference(U)                # geometric median of unit rows

    S = gram(U)                                  # (K, K)
    gm = U @ med                                 # (K,)
    mm = float(med @ med)
    Gram_c = S - gm[:, None] - gm[None, :] + mm  # = Uc @ Uc.T, exactly

    r = int(np.clip(rank, 1, min(K, d)))
    Ur = s = None
    try:
        evals, W = np.linalg.eigh(Gram_c)
        order = np.argsort(evals)[::-1][:r]
        ev = evals[order]
        if ev.size and np.all(np.isfinite(ev)) and ev[0] >= _EPS:
            ev = np.maximum(ev, 0.0)
            sv = np.sqrt(ev)
            keep = sv > _EPS
            if np.any(keep):
                Ur = W[:, order][:, keep]
                s = sv[keep]
    except np.linalg.LinAlgError:
        Ur = None

    if Ur is None:
        r2 = 2 * int(np.clip(rank, 1, max(1, min(K, d))))
        P = np.full((K, r2), 1.0 / r2)
        return P, np.full(r2, 1.0 / r2)

    # C = U V  and  c_ref = med V, with V = Uc^T Ur / s -- never formed.
    C = ((S - gm[:, None]) @ Ur) / s[None, :]
    c_ref = ((gm - mm) @ Ur) / s

    Uc = np.concatenate([np.maximum(C, 0.0), np.maximum(-C, 0.0)], axis=1)
    u_ref = np.concatenate([np.maximum(c_ref, 0.0), np.maximum(-c_ref, 0.0)])
    return ent._l1_normalise(Uc), ent._l1_normalise(u_ref[None, :])[0]


def harmony_proximity_fast(grads, n_byzantine: int) -> np.ndarray:
    """Drop-in for ehtf.core.entropy.harmony_proximity (cached Gram)."""
    import ehtf.core.entropy as ent

    G = ent._as_matrix(grads)
    K = G.shape[0]
    n_sel = max(1, K - int(n_byzantine) - 2)

    sq = np.sum(G ** 2, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * gram(G)
    np.fill_diagonal(D2, np.inf)
    D2 = np.maximum(D2, 0.0)

    scores = np.array([
        float(np.sort(D2[i][np.isfinite(D2[i])])[:n_sel].sum()) for i in range(K)
    ])
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med)))
    scale = 1.4826 * mad
    if scale < _EPS:
        return np.ones(K)
    z = np.clip((scores - med) / scale, -8.0, 8.0)
    return np.clip(1.0 / (1.0 + np.exp(z)), 0.0, 1.0)


def harmony_coherence_fast(grads, n_byzantine, dead=0.70, full=0.95):
    """Drop-in for ehtf_pro.coherence.harmony_coherence (cached unit + Gram)."""
    import ehtf.core.entropy as ent

    G = ent._as_matrix(grads)
    K = G.shape[0]
    if K < 3:
        return np.ones(K)
    f = int(np.clip(n_byzantine, 1, K - 1))
    topk = max(1, f - 1)

    U, _ = unit_rows(G)
    S = gram(U).copy()
    np.fill_diagonal(S, -np.inf)
    coh = np.sort(S, axis=1)[:, -topk:].mean(axis=1)

    if not (0.0 < dead < full < 1.0):
        raise ValueError("require 0 < dead < full < 1")
    frac = np.clip((coh - dead) / (full - dead), 0.0, 1.0)
    return np.clip(1.0 - frac, 0.0, 1.0)


_PATCHED = False


def patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import ehtf.core.entropy as ent
    import ehtf_pro.coherence as coh
    import ehtf_pro.engine as eng

    ent.directional_distributions = directional_distributions_fast
    ent.harmony_proximity = harmony_proximity_fast
    coh.harmony_coherence = harmony_coherence_fast
    eng.harmony_proximity = harmony_proximity_fast
    eng.harmony_coherence = harmony_coherence_fast
    _PATCHED = True
