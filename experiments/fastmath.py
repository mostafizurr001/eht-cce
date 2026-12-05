"""
Exact-equivalent fast Weiszfeld iterations.
===========================================

`ehtf.core.entropy.geometric_median` runs 200 Weiszfeld iterations on a
(K x d) matrix with d ~ 1e5. Each iteration materialises a (K, d) difference
array, so a single 25-round EHT-CCE run spends 33 of its 39 seconds there.
That cost makes the sweeps in this study (thousands of runs) impractical.

THE REWRITE IS ALGEBRAIC, NOT AN APPROXIMATION
----------------------------------------------
After the first iteration the Weiszfeld iterate is always an affine
combination of the rows:  y = G^T a  with  sum(a) = 1.  So every quantity the
loop needs can be computed in the K-dimensional coefficient space:

    ||g_i - y||^2 = (e_i - a)^T M (e_i - a),      M = G_c G_c^T   (K x K)

where G_c is G with the row-mean removed (distances are translation
invariant; centring keeps the Gram entries small so the subtraction does not
cancel catastrophically).  Per-iteration cost drops from O(Kd) to O(K^2).

Iteration 0 is still done in full dimension because the published
implementation initialises at the coordinate-wise median, which is NOT in the
row span.  Starting from iteration 1 the identity above is exact.

This module therefore reproduces the SAME iterates as the original, to
floating-point roundoff, and `verify()` checks that end to end.  Nothing about
the method changes; only the arithmetic used to evaluate it.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def geometric_median_fast(G: np.ndarray, iters: int = 200, tol: float = 1e-7) -> np.ndarray:
    """Drop-in for ehtf.core.entropy.geometric_median (same iterates)."""
    G = np.asarray(G, dtype=np.float64)
    K = G.shape[0]
    if K == 1:
        return G[0].copy()

    # Centred Gram WITHOUT materialising the centred matrix.  With
    # s = G mu and c = mu.mu,  (G-mu)(G-mu)^T = G G^T - s 1^T - 1 s^T + c 11^T.
    # Centring is kept for numerical safety (it keeps the Gram entries small so
    # the distance subtraction does not cancel); skipping the explicit copy
    # avoids one 16 MB allocation and one full pass per call, and this routine
    # is called 50 times per federated run.
    mu = G.mean(axis=0)
    Graw = G @ G.T
    sv = G @ mu
    cmu = float(mu @ mu)
    M = Graw - sv[:, None] - sv[None, :] + cmu

    # ---- iteration 0, in full dimension (init is the coordinate median) ----
    y0 = np.median(G, axis=0)
    d = np.linalg.norm(G - y0, axis=1)
    d = np.maximum(d, _EPS)
    w = 1.0 / d
    a = w / w.sum()                                # y1 = G^T a  (affine comb.)
    # || y1 - y0 || with y1 = G^T a, both expressed through the raw Gram
    gy0 = G @ y0
    step0 = float(a @ (Graw @ a) - 2.0 * (a @ gy0) + float(y0 @ y0))
    if not np.all(np.isfinite(a)):
        return y0
    if np.sqrt(max(step0, 0.0)) < tol:
        return G.T @ a

    # ---- iterations 1.. : pure K-dimensional ----
    for _ in range(iters - 1):
        # squared distances from every row to y = G^T a, via the Gram matrix
        Ma = M @ a                                 # (K,)
        aMa = float(a @ Ma)
        d2 = np.diag(M) - 2.0 * Ma + aMa
        d = np.sqrt(np.maximum(d2, 0.0))
        d = np.maximum(d, _EPS)
        w = 1.0 / d
        a_new = w / w.sum()
        if not np.all(np.isfinite(a_new)):
            return G.T @ a
        # || y_new - y || = sqrt( (a_new-a)^T M (a_new-a) ); both iterates are
        # affine combinations, so the centring offset cancels in the difference.
        da = a_new - a
        step2 = float(da @ (M @ da))
        a = a_new
        if np.sqrt(max(step2, 0.0)) < tol:
            break
    return G.T @ a


def weighted_geometric_median_fast(G, w, iters: int = 300, tol: float = 1e-9) -> np.ndarray:
    """Drop-in for ehtf_pro.aggregate.weighted_geometric_median.

    The published version initialises at the WEIGHTED MEAN, which already lies
    in the row span, so the coefficient-space identity is exact from iteration
    0 and no full-dimension pass is needed.
    """
    G = np.asarray(G, dtype=np.float64)
    w = np.maximum(np.asarray(w, dtype=np.float64).ravel(), 0.0)
    if w.shape[0] != G.shape[0]:
        raise ValueError("weight/point count mismatch")
    if w.sum() < _EPS:
        raise ValueError("all aggregation weights are zero")
    if G.shape[0] == 1:
        return G[0].copy()

    mu = G.mean(axis=0)
    sv = G @ mu
    M = (G @ G.T) - sv[:, None] - sv[None, :] + float(mu @ mu)
    diagM = np.diag(M).copy()

    a = w / w.sum()
    for _ in range(iters):
        Ma = M @ a
        d2 = diagM - 2.0 * Ma + float(a @ Ma)
        d = np.sqrt(np.maximum(d2, 0.0))
        nz = d > _EPS
        if not np.any(nz):
            return G.T @ a
        wd = np.zeros_like(d)
        wd[nz] = w[nz] / d[nz]
        s = wd.sum()
        if s < _EPS:
            return G.T @ a
        a_new = wd / s
        if not np.all(np.isfinite(a_new)):
            return G.T @ a
        da = a_new - a
        step = np.sqrt(max(float(da @ (M @ da)), 0.0))
        a = a_new
        if step < tol:
            break
    return G.T @ a


def _as_matrix_fast(grads):
    """Drop-in for ehtf.core.entropy._as_matrix with a zero-copy fast path.

    The published version always does `np.stack([...])`, a full (K, d) copy.
    The engine calls five signal functions per round, each of which re-stacks
    the same cohort -- five 16 MB copies per round, 2 GB per run, and this
    workload is memory-bandwidth bound.  When the caller already holds a
    C-contiguous float64 (K, d) matrix, the stack is pure waste: none of the
    signal functions writes to it (each derives a new array before modifying
    anything), so the matrix can be handed through untouched.
    """
    if (isinstance(grads, np.ndarray) and grads.ndim == 2
            and grads.dtype == np.float64 and grads.flags.c_contiguous):
        return grads
    return np.stack([np.asarray(g, dtype=np.float64).ravel() for g in grads], axis=0)


_PATCHED = False
_ORIGINALS = {}


def patch() -> None:
    """Install the fast paths over the published implementations.

    Every module that imported `geometric_median` by name is patched too, so
    there is exactly one implementation live in the process.
    """
    global _PATCHED
    if _PATCHED:
        return
    import ehtf.core.entropy as _ent
    import ehtf_pro.aggregate as _agg

    _ORIGINALS["_as_matrix"] = _ent._as_matrix
    _ORIGINALS["geometric_median"] = _ent.geometric_median
    _ent._as_matrix = _as_matrix_fast
    import ehtf_pro.coherence as _coh
    _coh._as_matrix = _as_matrix_fast
    _agg._as_matrix = _as_matrix_fast
    _ORIGINALS["weighted_geometric_median"] = _agg.weighted_geometric_median
    _ent.geometric_median = geometric_median_fast
    _agg.geometric_median = geometric_median_fast
    _agg.weighted_geometric_median = weighted_geometric_median_fast
    try:
        import ehtf_pro.engine as _eng
        _eng.weighted_geometric_median = weighted_geometric_median_fast
    except Exception:
        pass
    try:
        import benchmark_mnist as _bm
        _bm.weighted_geometric_median = weighted_geometric_median_fast
    except Exception:
        pass
    _PATCHED = True


def verify(seed: int = 0, K: int = 20, d: int = 101770, tol: float = 1e-8) -> dict:
    """Check the fast path against the published one on realistic input."""
    import ehtf.core.entropy as _ent
    import ehtf_pro.aggregate as _agg
    # Compare against the PUBLISHED implementations even after patch() has run.
    ref_gm = _ORIGINALS.get("geometric_median", _ent.geometric_median)
    wgm_ref = _ORIGINALS.get("weighted_geometric_median",
                             _agg.weighted_geometric_median)
    rng = np.random.default_rng(seed)
    out = {}
    # heterogeneous cohort with a tight colluding clique (the hard case)
    base = rng.normal(0, 1, d)
    G = np.stack([base * 0.2 + rng.normal(0, 1, d) for _ in range(K - 6)]
                 + [base + rng.normal(0, 0.02, d) for _ in range(6)])
    G *= np.linspace(0.5, 3.0, K)[:, None]
    y_ref = ref_gm(G)
    y_new = geometric_median_fast(G)
    out["gm_rel_err"] = float(np.linalg.norm(y_ref - y_new) / (np.linalg.norm(y_ref) + 1e-30))
    w = rng.uniform(0.1, 1.0, K)
    z_ref = wgm_ref(G, w)
    z_new = weighted_geometric_median_fast(G, w)
    out["wgm_rel_err"] = float(np.linalg.norm(z_ref - z_new) / (np.linalg.norm(z_ref) + 1e-30))
    out["ok"] = bool(out["gm_rel_err"] < tol and out["wgm_rel_err"] < tol)
    return out
