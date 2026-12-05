"""
EHT-Pro aggregation core.
=========================

This module is the contribution that pushes past the v3 (`eht2`) engine. It does
NOT touch v3's signals -- those are honest, tested, and earned, and I reuse them
verbatim. It adds two things at the AGGREGATION layer, which is where v3 left
measurable, documented headroom:

  1. A SELF-CORRECTING (two-pass) ROBUST REFERENCE.
  2. TRUST-WEIGHTED GEOMETRIC-MEDIAN AGGREGATION over the survivors.

--------------------------------------------------------------------------------
THE SPECIFIC v3 FAILURE THIS TARGETS
--------------------------------------------------------------------------------
v3's own benchmark.py header documents its residual failure honestly:

    "On sign_flip, one seed in ten degrades (~84% instead of ~97%). ... the 6
     colluding sign-flippers remain mutually coherent and drag the
     geometric-median reference toward themselves. The `align` signal then
     INVERTS -- it ranks attackers ABOVE honest clients."

The root cause is a single-pass reference. The geometric median is computed over
ALL K clients including the adversaries. With 30% colluding attackers who agree
with each other, the reference is pulled a bounded-but-nonzero amount toward the
attack direction. Every direction-sensitive signal (`align`, `dir`) is measured
against that contaminated reference, so on the unlucky seed they invert.

v3 reports it tried three fixes (consensus-weighting, dispersion-adaptive
weighting, prox-heavy) and all three were WORSE on mean accuracy. Those are all
FUSION-WEIGHT fixes -- they re-weight signals that are ALL reading a poisoned
reference. You cannot fix a poisoned reference by re-weighting the instruments
that read it. You have to clean the reference.

--------------------------------------------------------------------------------
FIX 1: SELF-CORRECTING REFERENCE
--------------------------------------------------------------------------------
Two passes.

  PASS 1 (provisional).  Compute the geometric median over all K clients. Score
    every client's cosine alignment to it. This is v3's reference -- we do not
    trust it, we use it only to get a provisional trust ranking.

  PASS 2 (corrected).  Drop the bottom-f clients by provisional alignment (f =
    estimated adversary count), then recompute the geometric median over ONLY
    the surviving K-f clients. THIS is the reference every signal is scored
    against.

Why this breaks the drag: the attackers' contribution to the reference is
removed BEFORE the reference is finalised. For the attackers to survive pass 1
they would have to align with the honest majority -- but if they align with the
honest majority they are no longer attacking. The drag and the attack are made
mutually exclusive. This is the same logical structure as v3's temporal signal
("the signal cannot be evaded without abandoning the attack"), applied to the
reference instead of to time.

This is NOT Multi-Krum. Multi-Krum SELECTS a fixed-size subset and averages it,
discarding the trust information about the survivors. Here the trimmed set is
used ONLY to build a clean reference; all K clients are then re-scored against
that clean reference and every client (including provisionally-dropped ones) can
recover full trust if the clean reference vindicates it. A client that pass 1
wrongly demoted (a benign non-IID outlier) is re-measured against the clean
reference in pass 2 and comes back. An attacker cannot.

--------------------------------------------------------------------------------
FIX 2: TRUST-WEIGHTED GEOMETRIC-MEDIAN AGGREGATION
--------------------------------------------------------------------------------
v3's final aggregation is a trust-WEIGHTED ARITHMETIC MEAN of the survivors.
A weighted mean has breakdown point 0 in the weights: a single attacker that
slips past the gate with nonzero weight moves the aggregate by an unbounded
amount proportional to its gradient norm.

We replace it with a trust-weighted GEOMETRIC MEDIAN (weighted Weiszfeld). The
geometric median has breakdown point 0.5: up to half the (weighted) mass can be
arbitrary and the output stays in the convex hull of the honest majority. This
adds a SECOND, INDEPENDENT layer of robustness UNDERNEATH the trust gate -- if
the gate lets an attacker through, the geometric median still contains the
damage. The trust weights bias the Weiszfeld iteration toward high-trust
clients, so it is not merely a median: it is a median that KNOWS which points to
prefer.

This is strictly a superset of robustness: on a clean round the weighted
geometric median of tightly-clustered honest gradients is essentially their
weighted mean (the Weiszfeld fixed point of a tight cluster is its centre), so
we lose nothing on clean accuracy. Under attack it degrades gracefully instead
of catastrophically. That asymmetry -- same clean behaviour, better worst case --
is exactly the property that raises WORST-CASE accuracy without a tuning knob.

--------------------------------------------------------------------------------
HONESTY
--------------------------------------------------------------------------------
Every claim above is checked in test_aggregate.py or measured in the benchmark.
No parameter here is tuned against test accuracy. `n_byzantine` is the standard
"known f" assumption every Byzantine-robust aggregator (Krum, Multi-Krum,
trimmed mean) already makes -- we are not assuming more than the baselines. The
trim fraction is f/K, derived from that same f, not a free knob.
"""
from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple

from ehtf.core.entropy import _as_matrix, geometric_median, _EPS


# ======================================================================
#  Weighted geometric median (weighted Weiszfeld)
# ======================================================================

def weighted_geometric_median(
    G: np.ndarray,
    w: np.ndarray,
    iters: int = 300,
    tol: float = 1e-9,
) -> np.ndarray:
    """
    Minimise sum_i w_i * ||g_i - y||_2 over y  (weighted Weiszfeld).

    w >= 0, not required to sum to 1 (the iteration is scale-invariant in w).
    Reduces to the ordinary geometric median when w is uniform, and to the
    weighted mean in the limit where one point carries all the weight.

    Breakdown point 0.5 in the WEIGHTED mass: the output stays in the convex
    hull of the majority-by-weight even if the minority-by-weight is arbitrary.
    """
    G = np.asarray(G, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64).ravel()
    if w.shape[0] != G.shape[0]:
        raise ValueError("weight/point count mismatch")
    w = np.maximum(w, 0.0)
    if w.sum() < _EPS:
        raise ValueError("all aggregation weights are zero")

    # Weighted-mean initialisation (good starting point inside the hull).
    y = (w[:, None] * G).sum(axis=0) / w.sum()

    for _ in range(iters):
        d = np.linalg.norm(G - y, axis=1)
        # If y coincides with a data point, that point's term is subgradient;
        # skip it (standard Weiszfeld degeneracy handling) to avoid 1/0.
        nz = d > _EPS
        if not np.any(nz):
            return y
        wd = w[nz] / d[nz]
        y_new = (wd[:, None] * G[nz]).sum(axis=0) / wd.sum()
        if not np.all(np.isfinite(y_new)):
            return y
        if np.linalg.norm(y_new - y) < tol:
            return y_new
        y = y_new
    return y


# ======================================================================
#  Self-correcting reference
# ======================================================================

def self_correcting_reference(
    grads: List[np.ndarray],
    n_byzantine: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Two-pass robust reference.

    Returns
    -------
    ref     : (d,) the CORRECTED reference direction (unit-normalised gradients'
              geometric median over the surviving cohort).
    kept    : (K,) bool mask of clients that survived pass 1 and defined the
              reference. (Diagnostic only -- ALL clients are re-scored against
              `ref` downstream; this mask does not gate anyone by itself.)

    The reference is built from UNIT-NORMALISED gradients so a scale attacker
    cannot dominate it by magnitude (same closed exploit as v3's directional
    field -- see entropy.directional_distributions STEP 0).
    """
    G_raw = _as_matrix(grads)
    K, d = G_raw.shape
    f = int(np.clip(n_byzantine, 0, max(0, (K - 1) // 2)))

    norms = np.linalg.norm(G_raw, axis=1, keepdims=True)
    norms = np.where(norms < _EPS, 1.0, norms)
    U = G_raw / norms                              # unit rows

    # ---- PASS 1: provisional reference over everyone ----
    ref1 = geometric_median(U)
    r1n = float(np.linalg.norm(ref1))
    if r1n < _EPS or f == 0:
        # Degenerate, or no adversary budget: single pass is all we can justify.
        return ref1, np.ones(K, dtype=bool)

    cos1 = (U @ ref1) / (np.linalg.norm(U, axis=1) * r1n + _EPS)

    # ---- drop the f least-aligned, recompute ----
    # Least aligned = most likely adversarial under the provisional reference.
    order = np.argsort(cos1)                        # ascending: worst first
    drop = order[:f]
    kept = np.ones(K, dtype=bool)
    kept[drop] = False

    ref2 = geometric_median(U[kept])
    if float(np.linalg.norm(ref2)) < _EPS:
        return ref1, np.ones(K, dtype=bool)         # fall back, never return 0
    return ref2, kept


def alignment_to_reference(grads: List[np.ndarray], ref: np.ndarray) -> np.ndarray:
    """
    Calibrated cosine-alignment trust to a GIVEN reference (the corrected one),
    in [0,1], HIGH = good. Same calibration shape as v3's harmony_alignment
    (median/MAD standardisation, sigmoid), but anchored to the clean reference
    instead of the raw-cohort geometric median.
    """
    G = _as_matrix(grads)
    rn = float(np.linalg.norm(ref))
    if rn < _EPS:
        return np.full(len(grads), 0.5)
    gn = np.linalg.norm(G, axis=1)
    gn = np.where(gn < _EPS, 1.0, gn)
    cos = np.clip((G @ ref) / (gn * rn), -1.0, 1.0)

    med = float(np.median(cos))
    mad = float(np.median(np.abs(cos - med)))
    scale = 1.4826 * mad
    if scale < 1e-6:
        return np.ones(len(grads))
    z = np.clip((cos - med) / scale, -8.0, 8.0)
    return np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)
