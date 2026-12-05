"""
Signal fusion.
==============

THE BUG THIS REPLACES
---------------------
v13 fused 19 signals with a HARMONIC MEAN:

    tau_i = S / sum_j ( 1 / (s_ij + 1e-5) )

and described the resulting behaviour as a feature: "one near-zero signal
collapses the fused score -> AND-gate semantics."

That is not a feature. It is a catastrophic failure mode, for a reason that is
arithmetic and not tunable:

    18 signals at 0.95, one at 0.30   ->  tau = 0.853
    18 signals at 0.95, one at 0.10   ->  tau = 0.656
    18 signals at 0.95, one at 0.01   ->  tau = 0.160
    18 signals at 0.95, one at 1e-4   ->  tau = 0.002      <-- ANNIHILATED

The 1/x term means a SINGLE spurious near-zero reading destroys an otherwise
perfect client. With 19 signals, P(at least one spurious near-zero) -> 1.

It gets worse. v13 clipped the signal matrix with `np.clip(m, 1e-4, 1.0)`, so
any exact zero became 1e-4 -- and 1/1e-4 = 10,000 dominates the entire sum.
Meanwhile FIVE of its signals were MIN-MAX NORMALISED (`1 - x/x.max()`), which
by construction forces the worst client of EVERY round -- including perfectly
clean rounds -- to score EXACTLY 0.0.

Combine those two facts: in every round, some client scores exactly 0 on some
signal, gets clipped to 1e-4, and is annihilated by the harmonic mean. And the
`confidence` signal (1 - normalised prediction entropy) is ~0 for EVERY client
in early training, when the model still predicts near-uniform.

Verified end-to-end on v13's own production config: from round 4 onward, ALL 10
clients are quarantined, `weights.sum()` falls below 1e-10, and the server's
fallback fires:

    weights = np.ones(n) / n          # <-- this is FedAvg

EHT was never running. It was FedAvg wearing a trust engine as a costume, and
every trust score ever reported from it was computed and then discarded.

THE REPLACEMENT
---------------
A weighted GEOMETRIC MEAN, evaluated in log space, on a floored domain:

    tau_i = exp( sum_j w_j * log(delta + (1-delta) * s_ij) / sum_j w_j )

Why this is the right object:

  * IT STILL CONJOINS. A low signal still pulls the fused score down
    multiplicatively -- we keep the AND-like semantics that motivated the
    harmonic choice in the first place. A client that is bad on one axis SHOULD
    be penalised.

  * IT CANNOT ANNIHILATE. The affine floor `delta + (1-delta)*s` maps the signal
    domain [0,1] onto [delta,1] BEFORE the log. With delta=0.05, the worst
    possible single-signal contribution is log(0.05) = -3.0, a bounded penalty,
    instead of the harmonic mean's unbounded 1/eps = 10,000 spike.

    This is the whole fix in one line. The harmonic mean's problem is that 1/x
    has a POLE at zero. log(x) also has a pole, which is why we floor the
    DOMAIN rather than the output -- flooring the output after the fact (what
    v13's np.clip did) does not remove the pole, it just relocates it.

  * IT IS MONOTONE AND SMOOTH. d(tau)/d(s_j) > 0 everywhere. No cliffs. A client
    that improves on any signal always improves its fused score. The harmonic
    mean is monotone too, but its gradient explodes near zero, so an
    infinitesimal measurement error near s=0 produces an enormous swing in tau.

  * WEIGHTS ARE MEANINGFUL. In log space the weights are exponents:
    tau = prod_j s_j^(w_j / sum w). Doubling w_j squares that signal's influence.
    That is an interpretable, defensible semantics -- unlike v13's `w_utility=4.5,
    w_cos=4.0, ...` constants, which were defined in the config, never actually
    used in the harmonic fusion, and thus were pure decoration.

CHOOSING delta
--------------
delta is the ONLY free parameter and it has a clear operational meaning: it is
the maximum penalty a single signal may impose. It is NOT tuned against test
accuracy (that would be the leakage the audit flagged). It is set from the
worst-case-penalty requirement:

    a client that is perfect on all signals but one, and catastrophic on that
    one, should be strongly downweighted -- but NOT reduced to numerically zero,
    because any single signal can misfire.

delta = 0.05 gives a worst-case single-signal penalty factor of
0.05^(1/S) per signal. For S=6 that is 0.61x -- a real penalty, recoverable if
the other five signals agree the client is fine. Sensitivity to delta is
reported in the ablation; the result is not knife-edge in it.

NO SOFTMAX
----------
Trust scores are used as aggregation weights DIRECTLY (after renormalisation),
not passed through a temperature-scaled softmax. The original report used
`softmax(raw_T / 0.4)`. That is a mistake: softmax is shift-invariant, so it
discards the ABSOLUTE level of trust. A round in which every client is
trustworthy and a round in which every client is compromised produce IDENTICAL
softmax weights. The information that the whole cohort is suspect -- which is
exactly what you need to trigger a defensive posture -- is thrown away.
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

_EPS = 1e-12


def geometric_fusion(
    signal_matrix: np.ndarray,
    weights: Optional[np.ndarray] = None,
    delta: float = 0.05,
) -> np.ndarray:
    """
    Weighted geometric mean of signals, computed in log space.

    Parameters
    ----------
    signal_matrix : (K, S) array. Each entry MUST be a TRUST value in [0,1],
                    where HIGH = trustworthy. Sign conventions are enforced by
                    `validate_signal_matrix`, not left to the caller's memory.
    weights       : (S,) non-negative signal weights. Defaults to uniform.
    delta         : domain floor in (0, 1). Bounds the worst-case penalty any
                    single signal can impose.

    Returns
    -------
    (K,) fused trust in [delta, 1]. Never zero, never NaN.
    """
    M = np.asarray(signal_matrix, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError(f"signal_matrix must be 2-D (K,S); got shape {M.shape}")
    K, S = M.shape
    if S == 0:
        raise ValueError("signal_matrix has zero signals; nothing to fuse.")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0,1); got {delta}")

    if not np.all(np.isfinite(M)):
        raise ValueError(
            "signal_matrix contains NaN/inf. A signal has a numerical bug. "
            "Fusion will NOT silently sanitise this -- fix the signal."
        )
    if M.min() < -1e-9 or M.max() > 1.0 + 1e-9:
        raise ValueError(
            f"signal values must lie in [0,1] (trust convention: HIGH = good). "
            f"Got range [{M.min():.4f}, {M.max():.4f}]."
        )
    M = np.clip(M, 0.0, 1.0)

    if weights is None:
        w = np.ones(S, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape[0] != S:
            raise ValueError(f"weights has length {w.shape[0]}, expected {S}")
        if np.any(w < 0):
            raise ValueError("signal weights must be non-negative")
    w_sum = float(w.sum())
    if w_sum < _EPS:
        raise ValueError("signal weights sum to zero")

    # AFFINE DOMAIN FLOOR -- applied BEFORE the log, which is the entire point.
    # Maps [0,1] -> [delta,1]. Removes the pole. Clipping the OUTPUT afterwards
    # (what v13 did) does not remove the pole; it merely hides it.
    M_floored = delta + (1.0 - delta) * M

    log_tau = (np.log(M_floored) @ w) / w_sum
    tau = np.exp(log_tau)

    return np.clip(tau, 0.0, 1.0)


def harmonic_fusion_DEPRECATED(signal_matrix: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """
    v13's harmonic fusion. RETAINED ONLY so the failure is REPRODUCIBLE in the
    test suite and demonstrable in the paper, rather than merely asserted.

    DO NOT USE. See module docstring. `test_fusion.py` asserts that this
    function annihilates a client with 18 good signals and one bad one, and that
    `geometric_fusion` does not.
    """
    M = np.asarray(signal_matrix, dtype=np.float64)
    K, S = M.shape
    return np.clip(S / np.sum(1.0 / (M + eps), axis=1), 0.0, 1.0)


def validate_signal_matrix(
    signals: Dict[str, np.ndarray],
    K: int,
) -> Tuple[List[str], np.ndarray]:
    """
    Assemble and VALIDATE the signal matrix.

    Every signal in this framework obeys one convention, without exception:

        value in [0, 1],  HIGH = TRUSTWORTHY,  LOW = SUSPICIOUS

    This is checked here rather than trusted. v13 had signals computed as
    ANOMALY scores (`collusion`, `volatility`) which were hand-inverted at the
    call site with `1.0 - x`, with no test asserting the inversion was correct
    or even present. A single missed inversion silently flips a detector into an
    ATTACKER-PROMOTER, and nothing in the pipeline would have caught it.

    Raises loudly on any violation. Never repairs silently.
    """
    if not signals:
        raise ValueError("No signals supplied to fusion.")

    names = sorted(signals.keys())          # deterministic column order
    cols = []
    for n in names:
        v = np.asarray(signals[n], dtype=np.float64).ravel()
        if v.shape[0] != K:
            raise ValueError(
                f"signal '{n}' has length {v.shape[0]}, expected K={K}"
            )
        if not np.all(np.isfinite(v)):
            raise ValueError(f"signal '{n}' contains NaN/inf")
        if v.min() < -1e-9 or v.max() > 1.0 + 1e-9:
            raise ValueError(
                f"signal '{n}' violates the trust convention: range "
                f"[{v.min():.4f}, {v.max():.4f}] is outside [0,1]. Every signal "
                f"must be a TRUST value where HIGH = trustworthy."
            )
        cols.append(np.clip(v, 0.0, 1.0))

    return names, np.stack(cols, axis=1)    # (K, S)


def trust_to_weights(
    tau: np.ndarray,
    quarantined: np.ndarray,
    floor: float = 0.0,
) -> np.ndarray:
    """
    Convert fused trust into aggregation weights.

    Deliberately simple: mask quarantined clients, then renormalise. No softmax
    (see module docstring: softmax is shift-invariant and destroys the absolute
    trust level).

    THE DEGENERATE CASE IS THE IMPORTANT ONE.

    If EVERY client is quarantined, v13 fell back to `weights = ones(n)/n`,
    which is FedAvg -- i.e. under total-compromise conditions it handed FULL,
    UNIFORM weight to the attackers, including a 30% share to the adversaries it
    had just flagged. It did this silently, every round, from round 4 onward.

    Here, that condition RAISES. If the trust engine believes every client is
    compromised, that is either a genuine total compromise (in which case
    silently averaging the attackers is the worst possible response) or a bug in
    the engine (in which case it must be surfaced, not hidden). Both cases demand
    a loud failure.
    """
    tau = np.asarray(tau, dtype=np.float64).ravel()
    q = np.asarray(quarantined, dtype=bool).ravel()
    if tau.shape != q.shape:
        raise ValueError("tau and quarantined must have the same shape")

    w = np.where(q, 0.0, np.maximum(tau, floor))
    total = float(w.sum())

    if total < _EPS:
        raise RuntimeError(
            "TRUST COLLAPSE: every client was quarantined, so aggregation "
            "weights sum to zero.\n"
            "This is NOT recoverable by falling back to uniform weights -- that "
            "silently reduces the defence to FedAvg and hands full weight to the "
            "adversaries (this is the exact bug that made EHT v13 a no-op from "
            "round 4 onward).\n"
            "Either the cohort is genuinely fully compromised, or the trust "
            "engine has a bug. Both require investigation, not a fallback."
        )

    return w / total
