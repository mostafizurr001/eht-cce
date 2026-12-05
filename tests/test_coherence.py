"""
Tests for the Cross-Client Coherence Entropy (CCE) signal.
These assert the PROPERTIES the paper claims, so the claims are checked, not
merely stated.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ehtf_pro.coherence import harmony_coherence


def _benign_cohort(K=14, d=200, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, d)
    # diverse non-IID clients: shared direction + heavy per-client noise
    return [base + rng.normal(0, 3, d) for _ in range(K)]


def test_clean_cohort_no_false_positive():
    """A diverse benign cohort must all score ~1.0 (no penalty)."""
    grads = _benign_cohort()
    s = harmony_coherence(grads, n_byzantine=4)
    assert s.min() > 0.9, f"clean cohort penalised: min={s.min()}"


def test_colluding_clique_detected():
    """An identical-update clique must score ~0.0 while benign stay ~1.0."""
    rng = np.random.default_rng(1)
    benign = _benign_cohort(K=10, seed=1)
    poison = rng.normal(0, 1, 200)
    clique = [poison.copy() for _ in range(4)]      # 4 identical attackers
    grads = benign + clique
    f = 4
    s = harmony_coherence(grads, n_byzantine=f)
    assert np.mean(s[-f:]) < 0.1, f"clique not caught: {s[-f:]}"
    assert np.mean(s[:-f]) > 0.8, f"benign penalised: {s[:-f]}"


def test_near_identical_clique_also_detected():
    """Attackers need only be NEAR-identical (tiny jitter), as real crafted
    updates are, not bit-identical."""
    rng = np.random.default_rng(2)
    benign = _benign_cohort(K=10, seed=2)
    poison = rng.normal(0, 1, 200)
    clique = [poison + rng.normal(0, 1e-3, 200) for _ in range(4)]
    s = harmony_coherence(benign + clique, n_byzantine=4)
    assert np.mean(s[-4:]) < 0.2


def test_scale_invariance():
    """A clique scaled up is still a clique (cosine is scale-free)."""
    rng = np.random.default_rng(3)
    benign = _benign_cohort(K=10, seed=3)
    poison = rng.normal(0, 1, 200)
    clique = [poison * (5 ** i) for i in range(4)]   # wildly different norms
    s = harmony_coherence(benign + clique, n_byzantine=4)
    assert np.mean(s[-4:]) < 0.1, "scale broke coherence detection"


def test_convention_bounds():
    """Output must obey the trust convention: [0,1], finite."""
    for seed in range(5):
        grads = _benign_cohort(seed=seed)
        s = harmony_coherence(grads, n_byzantine=4)
        assert np.all(np.isfinite(s))
        assert s.min() >= 0.0 and s.max() <= 1.0


def test_small_cohort_abstains():
    """With <3 clients there is no clique structure; must return full trust."""
    s = harmony_coherence([np.ones(10), np.ones(10)], n_byzantine=1)
    assert np.all(s == 1.0)
