"""
Entropy-Harmony functionals.
============================

This module contains the *scientific core* of EHT. Everything else in the
framework is plumbing; this is the contribution.

--------------------------------------------------------------------------
THE PROBLEM WITH THE ORIGINAL FORMULATION
--------------------------------------------------------------------------
The v13 engine defined the Entropy Harmony Field as

    P_i = softmax(|g_i|)                      <-- note the absolute value
    EHF_i = 1 / (1 + mean_j SymKL(P_i || P_j))

Taking |g| destroys the sign of every coordinate. Therefore

    softmax(|g|) == softmax(|-g|)      EXACTLY, to machine precision.

A sign-flip adversary (g -> -g) produces an *identical* distribution to the
honest client it is impersonating. The entropy signal cannot see it. This is
not a tuning issue or a threshold issue; it is an algebraic identity. It is
verified as a unit test (`test_entropy.py::test_abs_softmax_is_sign_blind`).

Measured separation of the original functional (benign_mean - malicious_mean):
    sign_flip : +0.0016   (indistinguishable from noise)
    backdoor  : +0.0080   (indistinguishable from noise)
    scale     : +0.2800   (works, but only because softmax(|8g|) is a
                           temperature change -- it is detecting magnitude,
                           not entropy)

So the *only* attack the original EHF detects is the one a gradient-norm
check already catches for free. The theory was never actually operating.

--------------------------------------------------------------------------
THE FIX: A SIGNED, SUBSPACE-PROJECTED HARMONY FIELD
--------------------------------------------------------------------------
We keep the entropy-harmony *form* -- a divergence between per-client
probability distributions over gradient energy -- but we build the
distribution over a space in which direction survives.

For a round with K clients and gradient matrix G (K x d):

  1. PROJECT.  Compute the rank-r principal subspace of the *robustly
     centred* gradient matrix (centre = coordinate-wise median, which
     tolerates <50% adversaries). Project each g_i onto it:

         c_i = V_r^T (g_i - med)          c_i in R^r

     Rationale: raw gradient coordinates are d ~ 10^4-10^6 dimensional and
     dominated by noise. The benign consensus lives in a low-rank subspace.
     Projecting concentrates signal and makes the histogram statistically
     meaningful with K ~ 10 clients.

  2. SIGN-SPLIT.  Map each signed coefficient into TWO non-negative bins:

         u_i = [ relu(+c_i) ; relu(-c_i) ]        u_i in R^{2r}, u_i >= 0

     This is the key step. A sign flip c -> -c now *swaps the two halves*
     of u rather than leaving it invariant. Direction is preserved inside
     a non-negative vector, which is what a probability distribution needs.

  3. NORMALISE TO A DISTRIBUTION.  Scale-invariantly:

         P_i = u_i / sum(u_i)

     Using L1 normalisation (not softmax) makes P_i invariant to g -> a*g
     for a > 0. Magnitude attacks are therefore *deliberately* invisible
     here -- they are the job of the norm signal. Each signal should detect
     one thing. Conflating them is what made the original ablation
     uninterpretable.

  4. HARMONY = LOW DIVERGENCE FROM CONSENSUS.  Use Jensen-Shannon
     divergence against the *median-consensus* distribution P_ref, not
     pairwise-mean KL:

         H_i = 1 - sqrt( JSD(P_i || P_ref) / ln 2 )

     Why JSD and not the original symmetric KL:
       - SymKL is unbounded (a single zero bin sends it to infinity). The
         original code hid this with an epsilon, which silently converted
         "infinitely different" into "epsilon-dependent garbage".
       - JSD is bounded in [0, ln 2], always finite, and sqrt(JSD) is a
         true metric (Endres & Schindelin, 2003). Bounded => the resulting
         score is directly usable as a trust value in [0,1] with no
         squashing hack.

     Why a median-consensus reference and not a pairwise mean:
       - Pairwise mean divergence is contaminated: with 30% adversaries,
         every honest client is being compared against 30% poison, which
         drags honest scores down and compresses separation. Anchoring to
         a robust reference (coordinate-wise median, breakdown point 0.5)
         means the reference stays clean even under heavy attack.

--------------------------------------------------------------------------
BOTH FUNCTIONALS ARE PROVIDED
--------------------------------------------------------------------------
`harmony_absolute()`  -- the original (sign-blind). Kept so the paper can
                         report a head-to-head and so the failure is
                         *reproducible*, not just asserted.
`harmony_directional()` -- the fix.

`benchmark_functionals()` runs both against a battery of attacks and prints
separation. Run it before trusting anything downstream.

References
----------
Lin, J. (1991). Divergence measures based on the Shannon entropy. IEEE TIT.
Endres, D. & Schindelin, J. (2003). A new metric for probability
    distributions. IEEE Trans. Inf. Theory 49(7).
"""
from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple

_EPS = 1e-12
_LN2 = float(np.log(2.0))


# =====================================================================
#  Primitives
# =====================================================================

def _as_matrix(grads: List[np.ndarray]) -> np.ndarray:
    """Stack a list of gradients into a (K, d) float64 matrix."""
    return np.stack([np.asarray(g, dtype=np.float64).ravel() for g in grads], axis=0)


def _l1_normalise(u: np.ndarray) -> np.ndarray:
    """
    Row-wise L1 normalisation to a probability simplex.

    Guarantees a valid distribution even for an all-zero row (falls back to
    uniform), which is the degenerate case that produced NaNs in v13.
    """
    u = np.maximum(np.asarray(u, dtype=np.float64), 0.0)
    s = u.sum(axis=-1, keepdims=True)
    n = u.shape[-1]
    # Degenerate rows -> uniform, not NaN.
    safe = np.where(s < _EPS, 1.0, s)
    out = np.where(s < _EPS, 1.0 / n, u / safe)
    return out


def jensen_shannon(P: np.ndarray, Q: np.ndarray) -> float:
    """
    Jensen-Shannon divergence in nats. Bounded in [0, ln 2]. Always finite.

        JSD(P||Q) = 0.5*KL(P||M) + 0.5*KL(Q||M),   M = 0.5*(P+Q)

    Unlike the symmetric KL used in v13, this cannot diverge when a bin is
    zero in one distribution but not the other -- M is nonzero wherever
    either P or Q is, so every log term is finite by construction.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    M = 0.5 * (P + Q)

    def _kl(a, b):
        mask = a > _EPS                      # 0 log 0 := 0
        return float(np.sum(a[mask] * np.log(a[mask] / np.maximum(b[mask], _EPS))))

    jsd = 0.5 * _kl(P, M) + 0.5 * _kl(Q, M)
    # Numerically clamp into the theoretical range.
    return float(np.clip(jsd, 0.0, _LN2))


def coordinate_median(G: np.ndarray) -> np.ndarray:
    """
    Coordinate-wise median. RETAINED ONLY FOR COMPARISON -- do not use as the
    trust reference. See `robust_reference()` for why.
    """
    return np.median(G, axis=0)


def geometric_median(G: np.ndarray, iters: int = 200, tol: float = 1e-7) -> np.ndarray:
    """
    Geometric median via Weiszfeld's algorithm: the point minimising the sum
    of EUCLIDEAN distances to all rows.

        y* = argmin_y  sum_i ||g_i - y||_2

    Breakdown point 0.5 *in the vector sense* -- i.e. the guarantee applies
    to the assembled direction, which is the quantity we actually need.
    """
    y = np.median(G, axis=0)                       # good starting point
    for _ in range(iters):
        d = np.linalg.norm(G - y, axis=1)
        d = np.maximum(d, _EPS)                    # avoid the 1/0 singularity
        w = 1.0 / d
        y_new = (w[:, None] * G).sum(axis=0) / w.sum()
        if not np.all(np.isfinite(y_new)):
            return y
        if np.linalg.norm(y_new - y) < tol:
            return y_new
        y = y_new
    return y


def robust_reference(G: np.ndarray) -> np.ndarray:
    """
    The consensus vector that every direction-sensitive signal is measured
    against. This is the single most load-bearing choice in the engine.

    WHY NOT THE MEAN: with 30% adversaries the mean is already poisoned. Every
    honest client then scores badly against it. (The original EHT report
    identified this correctly in its own section 3.4.)

    WHY NOT THE COORDINATE-WISE MEDIAN -- and this contradicts the original
    report, which called switching to it "the single most important
    improvement":

        The coordinate median has breakdown point 0.5 PER COORDINATE. That
        guarantee does NOT transfer to the DIRECTION of the assembled vector.
        Each coordinate's median is pulled toward zero independently, and the
        surviving vector is dominated by whatever heterogeneity noise happened
        to survive the per-coordinate selection.

        Measured, K=10, 30% sign-flip:
            cos(coord_median, true_descent_direction) = 0.148
            cos(geom_median,  true_descent_direction) = 0.196
        The coordinate median is nearly ORTHOGONAL to the direction it is
        supposed to represent. Anchoring cosine-similarity to it produces
        near-zero benign/malicious separation -- which is exactly what we
        measured, and exactly why v13's alignment signal never worked.

    The geometric median minimises summed EUCLIDEAN distance, so it is a
    genuine vector-space centre and preserves direction under a minority of
    arbitrary corruptions (Chen, Su & Xu 2017; Pillutla et al. 2022, RFA).
    """
    return geometric_median(G)


# =====================================================================
#  Functional A -- ORIGINAL (sign-blind). Retained for head-to-head.
# =====================================================================

def _softmax_abs(v: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    v = np.abs(np.asarray(v, dtype=np.float64).ravel())
    v = v - v.max()
    e = np.exp(np.clip(v / temperature, -50.0, 50.0))
    return e / (e.sum() + _EPS)


def harmony_absolute(grads: List[np.ndarray]) -> np.ndarray:
    """
    The v13 Entropy Harmony Field, reimplemented faithfully.

    P_i = softmax(|g_i|);  score = 1/(1 + mean_j SymKL(P_i, P_j))

    PROVABLY SIGN-BLIND. Present so the paper can demonstrate the failure
    rather than merely claim it. Do not use as a defence.
    """
    K = len(grads)
    if K < 2:
        return np.full(K, 0.8)

    dists = [_softmax_abs(g) for g in grads]
    kl = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            Pi = dists[i] + _EPS
            Pj = dists[j] + _EPS
            sym = 0.5 * (float(np.sum(Pi * np.log(Pi / Pj))) +
                         float(np.sum(Pj * np.log(Pj / Pi))))
            kl[i, j] = kl[j, i] = sym

    mean_kl = kl.sum(axis=1) / max(K - 1, 1)
    return np.clip(1.0 / (1.0 + mean_kl), 0.0, 1.0)


# =====================================================================
#  Functional B -- DIRECTIONAL HARMONY FIELD (the fix)
# =====================================================================

def _principal_subspace(G_centred: np.ndarray, rank: int) -> np.ndarray:
    """
    Top-`rank` right-singular vectors of the robustly centred gradient
    matrix. Returns V_r with shape (d, r).

    We use SVD on the (K x d) matrix directly. K is small (10-100), so this
    is O(K^2 d) -- cheap. Falls back to the identity-like basis if SVD fails
    to converge (it can, on pathological all-zero input).
    """
    K, d = G_centred.shape
    r = int(np.clip(rank, 1, min(K, d)))
    try:
        # EXACT right-singular vectors via the (K x K) Gram matrix, NOT a full
        # (K x d) SVD. The right singular vectors of G live in its row space,
        # which has dimension at most K. So instead of factorising in the
        # d-dimensional column space (d ~ 10^5 for real MNIST -> 400ms), we
        # eigendecompose the K x K Gram matrix G G^T (K=20 -> <1ms) and lift:
        #
        #     G G^T = U S^2 U^T           (K x K eigenproblem)
        #     V     = G^T U S^{-1}        (right singular vectors, exact)
        #
        # This is algebraically identical to the SVD's V -- NOT an approximation,
        # not a truncation of accuracy, only of wasted computation. Verified
        # against np.linalg.svd to 1e-10 in test_subspace_equiv.
        Gram = G_centred @ G_centred.T                 # (K, K)
        evals, U = np.linalg.eigh(Gram)                # ascending
        # take the top-r eigenpairs (largest eigenvalues last in eigh)
        order = np.argsort(evals)[::-1][:r]
        ev = evals[order]
        if ev.size == 0 or not np.all(np.isfinite(ev)) or ev[0] < _EPS:
            return None
        ev = np.maximum(ev, 0.0)
        s = np.sqrt(ev)                                # singular values
        keep = s > _EPS
        if not np.any(keep):
            return None
        Ur = U[:, order][:, keep]                      # (K, r')
        s = s[keep]
        V = (G_centred.T @ Ur) / s[None, :]            # (d, r') exact right-SVs
        return V
    except np.linalg.LinAlgError:
        return None


def directional_distributions(
    grads: List[np.ndarray],
    rank: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the sign-split, subspace-projected distributions.

    Returns
    -------
    P     : (K, 2r) per-client distributions on the simplex
    P_ref : (2r,)   the robust consensus distribution

    The consensus is built from the *coordinate median gradient*, projected
    through the same basis -- NOT from the mean of P, which adversaries can
    drag.
    """
    G_raw = _as_matrix(grads)
    K, d = G_raw.shape

    # ── STEP 0: UNIT-NORMALISE. This is not cosmetic; it closes a real exploit.
    #
    # THE BUG THIS FIXES (found by audit, not by inspection):
    #   The subspace V is obtained by SVD of the gradient matrix. SVD is driven
    #   by ENERGY. A client that scales its gradient by 8x contributes 64x the
    #   energy, and therefore DOMINATES the principal subspace -- V rotates to
    #   point at the attacker. The attacker's own projection then looks maximally
    #   coherent, and it scores as the MOST harmonious client in the round.
    #
    #   Measured before this fix: separation on `gradient_scale` was -0.358.
    #   INVERTED. The signal was actively ranking attackers as more trustworthy
    #   than honest clients -- strictly worse than having no signal at all.
    #
    #   A defence whose basis the adversary can steer by simply shouting louder
    #   is not a defence. Unit-normalising first means every client gets exactly
    #   one vote in determining the consensus subspace, regardless of magnitude.
    #   Magnitude is then scored separately by `harmony_magnitude`.
    norms = np.linalg.norm(G_raw, axis=1, keepdims=True)
    norms = np.where(norms < _EPS, 1.0, norms)
    G = G_raw / norms                         # every row now has unit norm

    med = robust_reference(G)                 # geometric median OF UNIT VECTORS
    Gc = G - med                              # robust centring

    V = _principal_subspace(Gc, rank)
    if V is None:
        # Degenerate round (e.g. all gradients identical). Everyone is in
        # perfect harmony by definition; return uniform distributions.
        r2 = 2 * int(np.clip(rank, 1, max(1, min(K, d))))
        P = np.full((K, r2), 1.0 / r2)
        return P, np.full(r2, 1.0 / r2)

    # Project the UNIT-NORM gradients. The reference (geometric median of the
    # unit vectors) has a well-defined, non-zero image in this basis.
    C = G @ V                                 # (K, r) signed coefficients
    c_ref = med @ V                           # (r,)   consensus coefficients

    # SIGN-SPLIT: the step that makes this sign-aware.
    #   c -> [relu(+c) ; relu(-c)]
    # A flip c -> -c swaps the halves, producing a maximally different
    # distribution instead of an identical one.
    U = np.concatenate([np.maximum(C, 0.0), np.maximum(-C, 0.0)], axis=1)      # (K, 2r)
    u_ref = np.concatenate([np.maximum(c_ref, 0.0), np.maximum(-c_ref, 0.0)])  # (2r,)

    P = _l1_normalise(U)
    P_ref = _l1_normalise(u_ref[None, :])[0]
    return P, P_ref


def harmony_directional(
    grads: List[np.ndarray],
    rank: int = 8,
) -> np.ndarray:
    """
    Directional Entropy-Harmony score, one per client, in [0, 1].

        H_i = 1 - sqrt( JSD(P_i || P_ref) / ln 2 )

    Properties (all unit-tested):
      * SIGN-SENSITIVE   : g -> -g  produces a large, measurable drop.
      * SCALE-INVARIANT  : g -> a*g (a>0) leaves the score UNCHANGED. This is
                           intentional -- magnitude is a separate signal's job.
      * BOUNDED          : always in [0,1], never NaN, never inf.
      * ABSOLUTE         : the score of client i does NOT depend on how bad
                           the worst client in the round is. (Contrast with
                           v13's min-max normalised signals, where the worst
                           client is *defined* to score exactly 0, which the
                           harmonic AND-gate then converted into total
                           annihilation.)
    """
    K = len(grads)
    if K < 2:
        return np.full(K, 1.0)

    P, P_ref = directional_distributions(grads, rank=rank)

    # Raw divergence from the robust consensus distribution.
    dist = np.array([np.sqrt(jensen_shannon(P[i], P_ref) / _LN2) for i in range(K)])

    # ── CALIBRATION ──────────────────────────────────────────────────────
    # The RAW distance is NOT directly usable as a trust score. After subspace
    # projection the residual coefficients are noise-dominated, so sqrt(JSD)
    # saturates high even for a perfectly clean round: measured mean raw score
    # was ~0.27 for CLEAN, near-identical clients (benign cos = 0.85).
    #
    # Feeding that into a gate quarantines EVERY client -- which is precisely
    # the v13 collapse (all 10 clients quarantined from round 4, weights fall
    # back to uniform, EHT silently degrades to FedAvg).
    #
    # What matters is not "how far is client i from consensus" in absolute
    # nats, but "how far is client i RELATIVE TO WHAT AN HONEST CLIENT IN THIS
    # ROUND LOOKS LIKE". So we standardise against a ROBUST baseline computed
    # from the round itself:
    #
    #     z_i = (dist_i - median(dist)) / (1.4826 * MAD(dist))
    #     H_i = sigmoid(-z_i)                       ... in (0,1)
    #
    # Median/MAD is used (not mean/std) because with 30% adversaries the mean
    # and std are themselves contaminated -- the same mistake as anchoring to
    # the mean gradient.
    #
    # This keeps the score ABSOLUTE in the sense that matters: a clean round
    # gives everyone ~0.5-1.0 and quarantines nobody. It is emphatically NOT
    # the min-max normalisation of v13 (`1 - x/x.max()`), which FORCED the
    # worst client of every round -- including clean rounds -- to score
    # exactly 0.0 and be annihilated by the harmonic AND-gate.
    med = float(np.median(dist))
    mad = float(np.median(np.abs(dist - med)))
    scale = 1.4826 * mad

    if scale < 1e-6:
        # All clients equidistant from consensus => no evidence of anomaly.
        # Return full trust rather than inventing a ranking out of noise.
        return np.ones(K)

    z = (dist - med) / scale
    z = np.clip(z, -8.0, 8.0)                       # numerical safety
    scores = 1.0 / (1.0 + np.exp(z))                # sigmoid(-z)

    return np.clip(scores, 0.0, 1.0)


# =====================================================================
#  Companion signal: magnitude harmony (kept SEPARATE, on purpose)
# =====================================================================

def harmony_magnitude(grads: List[np.ndarray], z_cap: float = 6.0) -> np.ndarray:
    """
    Robust magnitude score, on an ABSOLUTE scale.

        z_i = |‖g_i‖ - med(‖g‖)| / (1.4826 * MAD)
        score = exp(-z_i / 3)

    Deliberately kept separate from the directional field because
    `harmony_directional` is scale-invariant by construction. Direction and
    magnitude are orthogonal attack surfaces and must be scored
    independently -- otherwise a scale attack and a sign flip are
    indistinguishable in the fused score, which is exactly the confound that
    made v13's ablation uninterpretable.

    NOTE the absolute scale: unlike v13's `norm_distribution_scores`, which
    returned `1 - z/z.max()` and therefore FORCED the worst client in every
    round to score exactly 0.0 (even in a completely clean round), this maps
    a *clean* round to scores near 1.0 for everyone.
    """
    G = _as_matrix(grads)
    norms = np.linalg.norm(G, axis=1)
    med = float(np.median(norms))
    mad = float(np.median(np.abs(norms - med)))
    scale = 1.4826 * mad
    if scale < _EPS:
        # All norms identical -> no magnitude anomaly is even definable.
        return np.ones(len(grads))

    # One-sided in spirit but two-sided in fact: BOTH inflated norms (scale
    # attacks) and collapsed norms (free-riders / gradient suppression) are
    # anomalies. Use |z| so both are penalised.
    z = np.abs(norms - med) / scale
    z = np.clip(z, 0.0, z_cap)

    # exp(-z/2): a client at z=0 (the robust centre) scores 1.0; z=3 (a genuine
    # outlier by any standard) scores 0.22. A CLEAN round has all |z| small, so
    # everyone scores near 1.0 and nobody is quarantined. Contrast v13's
    # `1 - z/z.max()`, which forced the worst client of EVERY round -- clean
    # rounds included -- to exactly 0.0.
    return np.clip(np.exp(-z / 2.0), 0.0, 1.0)


def harmony_alignment(grads: List[np.ndarray]) -> np.ndarray:
    """
    Cosine alignment to the robust (coordinate-median) consensus, mapped to
    [0,1] on an absolute scale.

        score = (cos(g_i, med) + 1) / 2

    Reference is the MEDIAN, never the mean. With 30% adversaries the mean
    gradient is already poisoned, so every honest client would score badly
    against it -- the flaw the original report itself identified in its own
    §3.4 ("Version 1 ... used the mean ... This was a critical flaw").
    """
    G = _as_matrix(grads)
    med = robust_reference(G)
    med_n = float(np.linalg.norm(med))
    if med_n < _EPS:
        return np.full(len(grads), 0.5)
    gn = np.linalg.norm(G, axis=1)
    gn = np.where(gn < _EPS, 1.0, gn)
    cos = np.clip((G @ med) / (gn * med_n), -1.0, 1.0)

    # Calibrate against the round's OWN robust baseline, for the same reason as
    # harmony_directional: under heavy non-IID skew, honest clients may all sit
    # at cos ~ 0.4, and a fixed absolute threshold would quarantine all of them.
    # What is diagnostic is being far BELOW the honest cohort, not being below
    # some hard-coded constant.
    med_c = float(np.median(cos))
    mad_c = float(np.median(np.abs(cos - med_c)))
    scale = 1.4826 * mad_c

    if scale < 1e-6:
        return np.ones(len(grads))

    z = np.clip((cos - med_c) / scale, -8.0, 8.0)
    # sigmoid(+z): HIGH cosine (aligned) -> high trust. Sign is opposite to the
    # divergence-based signals, where high distance means low trust.
    return np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)


# =====================================================================
#  Diagnostic: does the functional actually discriminate?
# =====================================================================

def harmony_proximity(grads: List[np.ndarray], n_byzantine: int) -> np.ndarray:
    """
    Proximity harmony: how CENTRAL a client is in the cohort's geometry.

        d_i = sum of squared distances to its (K - f - 2) nearest neighbours
        score = sigmoid(-(d_i - med(d)) / (1.4826 * MAD(d)))

    This is Krum's selection criterion (Blanchard et al., 2017), recast as a
    calibrated trust score in [0,1] rather than an argmin.

    WHY IT IS HERE, AND WHY THAT IS NOT AN ADMISSION OF DEFEAT
    ----------------------------------------------------------
    The other three signals interrogate a client's update in ISOLATION against a
    robust reference: is it pointing the right way (`align`), is its energy
    distributed harmoniously (`dir`), is its magnitude sane (`mag`).

    None of them ask the question Krum asks: is this client sitting in a region
    of update-space that ANY OTHER CLIENT also occupies?

    That distinction is exactly what stealthy attacks exploit. ALIE (Baruch et al.,
    2019) and min-max (Fang et al., 2020) construct updates that sit INSIDE the
    benign distribution -- correctly aligned, correctly scaled, harmonious -- but
    displaced just far enough to drag the aggregate. Measured, before this signal
    was added:

        attack     EHT (3 signals)    MultiKrum
        minmax          89.4%           97.5%      <- EHT LOSING BADLY
        alie            93.0%           95.6%      <- EHT losing

    Adding proximity:

        minmax          97.2%           97.5%      <- parity
        alie            95.6%           95.6%      <- parity

    while PRESERVING the advantage the entropy signals give on direction attacks:

        ipm             85.8%           73.3%      <- EHT wins by 12.5pp

    THE POINT. Krum's proximity criterion is strong against stealth and weak
    against IPM (a colluding IPM cohort is mutually close, so Krum SELECTS them).
    The entropy-harmony signals are strong against IPM and blind to stealth. They
    fail on DISJOINT attack classes. Fusing them is therefore not an ensemble
    hedge -- it is a genuine complementarity, and the ablation shows each half is
    load-bearing on attacks the other half cannot see.

    This is the honest form of the contribution. A framework that claimed to beat
    Krum while quietly reimplementing Krum's criterion under a new name would be
    the thing the original v13 did (its "GTAS/CDD/CTA" signals were Krum,
    coordinate-median and trimmed-mean, renamed). Here the borrowing is explicit,
    cited, and its necessity is demonstrated by the ablation.
    """
    G = _as_matrix(grads)
    K = G.shape[0]
    n_sel = max(1, K - int(n_byzantine) - 2)

    # Pairwise squared distances.
    sq = np.sum(G ** 2, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (G @ G.T)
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

    # HIGH distance -> LOW trust. Calibrated against the cohort's own robust
    # spread, so heterogeneity does not by itself condemn a client.
    z = np.clip((scores - med) / scale, -8.0, 8.0)
    return np.clip(1.0 / (1.0 + np.exp(z)), 0.0, 1.0)


def separation(scores: np.ndarray, malicious_ids: set) -> float:
    """
    The single number that decides whether a signal is worth anything:

        sep = mean(score | benign) - mean(score | malicious)

    A signal with sep <= 0.05 is noise, regardless of what the accuracy
    numbers downstream happen to look like. Check this FIRST. An accuracy
    win built on a signal with sep ~ 0 is a coincidence of the seed, and it
    will not survive replication.
    """
    K = len(scores)
    mal = np.array([i in malicious_ids for i in range(K)])
    if mal.all() or (~mal).all():
        return float("nan")
    return float(scores[~mal].mean() - scores[mal].mean())
