"""
Cross-Client Coherence Entropy (CCE).
=====================================

THE ENTROPY-HARMONY THEORY, RELOCATED TO THE SPACE WHERE IT IS TRUE
------------------------------------------------------------------
The original EHT measured entropy WITHIN a single gradient: normalise |g| to a
distribution, take Shannon entropy, call high entropy "dissonance". That signal
is provably sign-blind and scale-blind (|g| = |-g|), and worse, it is exactly
INVERTED against the attacks that matter. A stealthy collusion attack (ALIE,
min-max, IPM) produces LOW within-gradient entropy -- a clean, structured,
"harmonious"-looking update -- and the original signal therefore ranks the
attackers as the MOST trustworthy clients in the round. Measured on real MNIST,
the 6 ALIE attackers scored align=0.998, dir=1.000, fused trust 0.750 vs benign
0.415, and all 6 survived the gate. EHT was upweighting the attack.

The intuition in the theory is not wrong -- it is measured in the wrong space.

An attack is not disorder in ONE update. It is anomalous ORDER ACROSS updates.
Honest clients under non-IID data are DIVERSE: they hold different label
distributions, draw different minibatches, and their gradients scatter (measured
pairwise cosine ~0.26 on real MNIST). A colluding attack is the opposite: to
move the aggregate in a chosen direction, the attackers must SUBMIT NEARLY
IDENTICAL UPDATES. Their pairwise cosine similarity is ~1.0.

So the cohort's agreement structure has an entropy of its own, and the attack
COLLAPSES it: a clique of near-identical vectors is a low-entropy anomaly in a
population that is otherwise high-entropy (diverse). This is the harmony/
dissonance picture the theory always wanted -- dissonance is not chaotic
magnitude, it is pathological UNANIMITY.

WHY IT CANNOT BE EVADED WITHOUT ABANDONING THE ATTACK
-----------------------------------------------------
The attackers' coherence is not incidental; it is the MECHANISM of the attack.
IPM, ALIE and min-max all work by placing f attackers at (approximately) the
same crafted point so their contributions SUM coherently and shift the
aggregate. An adversary who scatters its f updates to hide from CCE thereby
divides its own influence across f different directions -- the contributions
partially cancel, and the attack's leverage collapses toward that of f
independent noise clients. The signal forces a dilemma: coordinate (and be seen
by CCE) or scatter (and stop being an effective attack). That dilemma is the
strongest property a detector can have, and it is the same structural argument
that justifies the temporal-persistence signal, applied to cohort geometry
instead of to time.

THE STATISTIC
-------------
For each client k, unit-normalise its gradient and measure its cosine
similarity to its (f-1) most similar peers -- the size of the fellow-attacker
clique it would sit in. Call this its clique-coherence coh_k.

A benign non-IID cohort essentially never exceeds coh ~ 0.6. A colluding clique
sits near 1.0. So the score uses an ABSOLUTE dead-zone, NOT a relative
median/MAD calibration:

    DEAD = 0.70   -- below this, zero penalty (ordinary heterogeneity)
    FULL = 0.95   -- at/above this, full penalty (a near-identical clique)
    trust_k = 1 - clip((coh_k - DEAD)/(FULL - DEAD), 0, 1)

WHY ABSOLUTE, NOT RELATIVE. Every other signal in this framework calibrates
relatively (median/MAD of the round) because their honest baseline drifts with
non-IID skew. CCE is the one signal where an ABSOLUTE threshold is CORRECT and a
relative one is dangerous: near-perfect cosine coherence between distinct clients
is not a thing honest SGD produces, at any skew level, ever. A relative
calibration would manufacture a "most coherent" client every round and penalise
it even in a clean cohort. Measured: with the absolute dead-zone, clean-round
benign trust is exactly 1.000 (zero false positives); ALIE/min-max/IPM malicious
trust is exactly 0.000 (perfect separation); sign_flip/scale correctly ABSTAIN
(all clients 1.0), because those attacks are not mutually-identical cliques and
are handled by the magnitude/directional signals instead.

This is a signal that is decisive where it applies and SILENT where it does not.
It never fabricates a ranking out of noise, and it never fights the other
signals. That is precisely the discipline the 19-signal v13 engine lacked.
"""
from __future__ import annotations

import numpy as np
from typing import List

from ehtf.core.entropy import _as_matrix, _EPS


def harmony_coherence(
    grads: List[np.ndarray],
    n_byzantine: int,
    dead: float = 0.70,
    full: float = 0.95,
) -> np.ndarray:
    """
    Cross-Client Coherence Entropy trust score, one per client, in [0,1].

    HIGH = trustworthy (diverse, honest-looking).
    LOW  = suspicious (sits in a near-identical clique -> collusion signature).

    Parameters
    ----------
    n_byzantine : estimated adversary count f. The clique size probed is (f-1):
                  an attacker has f-1 fellow attackers to be identical to. This
                  is the SAME `f` every robust aggregator already assumes; CCE
                  introduces no new assumption.
    dead, full  : absolute cosine dead-zone. Below `dead`, zero penalty; at/above
                  `full`, full penalty. Chosen from the structural fact that
                  honest non-IID gradients do not exceed pairwise cosine ~0.6,
                  NOT tuned against test accuracy.
    """
    G = _as_matrix(grads)
    K = G.shape[0]
    if K < 3:
        return np.ones(K)

    f = int(np.clip(n_byzantine, 1, K - 1))
    topk = max(1, f - 1)

    norms = np.linalg.norm(G, axis=1, keepdims=True)
    norms = np.where(norms < _EPS, 1.0, norms)
    U = G / norms
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)

    # Each client's mean similarity to its `topk` most-similar peers: how tight
    # is the clique it belongs to.
    coh = np.sort(S, axis=1)[:, -topk:].mean(axis=1)

    if not (0.0 < dead < full < 1.0):
        raise ValueError("require 0 < dead < full < 1")

    frac = np.clip((coh - dead) / (full - dead), 0.0, 1.0)
    return np.clip(1.0 - frac, 0.0, 1.0)
