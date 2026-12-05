"""
Invariant tests. Every test here corresponds to a REAL bug that was found by
measurement in this codebase (or its v13 predecessor), not to a hypothetical.

Run:  python -m pytest tests/ -v
"""
import numpy as np
import pytest

from ehtf.core.entropy import (
    harmony_absolute, harmony_directional, harmony_magnitude, harmony_alignment,
    jensen_shannon, geometric_median, coordinate_median, separation, _softmax_abs,
    _as_matrix,
)
from ehtf.core.temporal import TemporalHarmonyTracker
from ehtf.core.fusion import (
    geometric_fusion, harmonic_fusion_DEPRECATED, validate_signal_matrix,
    trust_to_weights,
)

D, K, NM = 400, 10, 3
MAL = set(range(NM))


def _sigma(cos, d):
    return float(np.sqrt(1.0 / cos ** 2 - 1.0) / np.sqrt(d))


def make_grads(attack="none", seed=0, benign_cos=0.55, eps=0.8, backdoor_dir=None):
    rng = np.random.default_rng(seed)
    s = _sigma(benign_cos, D)
    td = rng.normal(0, 1, D); td /= np.linalg.norm(td)
    if backdoor_dir is None:
        backdoor_dir = rng.normal(0, 1, D); backdoor_dir /= np.linalg.norm(backdoor_dir)
    out = []
    for k in range(K):
        g = td + rng.normal(0, s, D)
        if k in MAL:
            if attack == "sign_flip":       g = -g
            elif attack == "scale":         g = g * 8.0
            elif attack == "random":        g = rng.normal(0, 1, D)
            elif attack == "backdoor":      g = g + eps * np.linalg.norm(g) * backdoor_dir
            elif attack == "ipm":
                g = -0.4 * td + rng.normal(0, s, D)
                g = g / np.linalg.norm(g) * np.linalg.norm(td)
        out.append(g)
    return out


# =====================================================================
#  THE v13 FAILURES -- reproduced as regression tests.
# =====================================================================

def test_abs_softmax_is_sign_blind():
    """
    THE CORE DEFECT OF THE ORIGINAL EHT.

    softmax(|g|) == softmax(|-g|) EXACTLY. Not approximately. The v13 Entropy
    Harmony Field therefore cannot see a sign-flip attack, by algebra. No
    threshold, weight, or gate can recover information that was destroyed by
    the absolute value.
    """
    rng = np.random.default_rng(0)
    g = rng.normal(0, 1, D)
    assert np.max(np.abs(_softmax_abs(g) - _softmax_abs(-g))) == 0.0


def test_v13_entropy_fails_on_signflip_new_one_does_not():
    """The fix must be demonstrable, not merely asserted."""
    seps_old, seps_new = [], []
    for s in range(20):
        g = make_grads("sign_flip", seed=s)
        seps_old.append(separation(harmony_absolute(g), MAL))
        seps_new.append(separation(harmony_directional(g), MAL))
    assert np.mean(seps_old) < 0.05,  "v13 EHF should be blind to sign-flip"
    assert np.mean(seps_new) > 0.25,  "directional EHF must detect sign-flip"


def test_harmonic_fusion_annihilates_a_good_client():
    """
    v13's harmonic AND-gate: 18 signals at 0.95 and one at 1e-4 collapses the
    fused score to ~0.002 -- the client is destroyed by a single spurious
    reading. This is why every client ended up quarantined.
    """
    m = np.full((1, 19), 0.95)
    m[0, 0] = 1e-4
    assert harmonic_fusion_DEPRECATED(m)[0] < 0.01


def test_geometric_fusion_does_not_annihilate():
    """The replacement penalises the same client, but does not destroy it."""
    m = np.full((1, 19), 0.95)
    m[0, 0] = 1e-4
    tau = geometric_fusion(m, delta=0.05)[0]
    assert 0.30 < tau < 0.90, f"expected a bounded penalty, got {tau}"


def test_total_quarantine_raises_instead_of_becoming_fedavg():
    """
    THE BUG THAT HID FOR THREE VERSIONS.

    When all clients were quarantined, v13's server did:
        weights = np.ones(n)/n
    which is FedAvg -- silently handing full uniform weight to the attackers it
    had just flagged. It must fail loudly instead.
    """
    with pytest.raises(RuntimeError, match="TRUST COLLAPSE"):
        trust_to_weights(np.full(K, 0.5), np.ones(K, dtype=bool))


def test_weights_never_silently_uniform_under_attack():
    """
    A direct guard against the v13 no-op. Under a strong sign-flip attack, the
    aggregation weights MUST differ from uniform. If they equal 1/K, the trust
    engine contributed nothing and we are running FedAvg.
    """
    g = make_grads("sign_flip", seed=3)
    sig = {
        "dir":   harmony_directional(g),
        "align": harmony_alignment(g),
        "mag":   harmony_magnitude(g),
    }
    _, M = validate_signal_matrix(sig, K)
    tau = geometric_fusion(M)
    w = trust_to_weights(tau, np.zeros(K, dtype=bool))
    assert not np.allclose(w, 1.0 / K, atol=1e-3), "trust engine is a no-op!"
    assert w[:NM].sum() < w[NM:].sum() / 2, "attackers must be downweighted"


def test_coordinate_median_is_a_bad_reference():
    """
    Contradicts the original report's section 3.4, which called switching to the
    coordinate-wise median 'the single most important improvement'.

    The coordinate median has breakdown 0.5 PER COORDINATE, but that guarantee
    does not transfer to the DIRECTION of the assembled vector. It ends up nearly
    orthogonal to the true descent direction. The geometric median does not.
    """
    rng = np.random.default_rng(1)
    s = _sigma(0.55, D)
    td = rng.normal(0, 1, D); td /= np.linalg.norm(td)
    G = []
    for k in range(K):
        g = td + rng.normal(0, s, D)
        if k in MAL:
            g = -g
        G.append(g)
    G = _as_matrix(G)
    cm, gm = coordinate_median(G), geometric_median(G)
    cos_cm = float(cm @ td / (np.linalg.norm(cm) + 1e-12))
    cos_gm = float(gm @ td / (np.linalg.norm(gm) + 1e-12))
    assert cos_gm > cos_cm, "geometric median must track direction better"


# =====================================================================
#  PROPERTIES THE NEW SIGNALS MUST HAVE
# =====================================================================

def test_directional_is_scale_invariant():
    """
    Scaling a gradient by a>0 must NOT change its directional harmony. Magnitude
    is a separate signal's job. Conflating them made v13's ablation unreadable.
    """
    g = make_grads("none", seed=5)
    a = harmony_directional(g)
    g2 = [x * 7.0 if i == 0 else x for i, x in enumerate(g)]
    b = harmony_directional(g2)
    assert np.abs(a[0] - b[0]) < 0.15


def test_scale_attacker_cannot_hijack_the_subspace():
    """
    REGRESSION: high-norm clients were dominating the SVD (energy ~ norm^2), so
    the principal subspace rotated toward the attacker, and the attacker then
    scored as the MOST harmonious client. Measured separation was -0.358:
    the signal was actively promoting attackers. Unit-normalising before the SVD
    closes it.
    """
    seps = [separation(harmony_directional(make_grads("scale", seed=s)), MAL)
            for s in range(20)]
    assert np.mean(seps) > -0.05, "scale attackers must not score HIGHER than benign"


def test_no_false_positives_on_clean_rounds():
    """
    A detector that punishes honest heterogeneous clients will quarantine them
    and collapse the model. Test across a wide non-IID range.
    """
    for bc in (0.85, 0.55, 0.25):
        seps = [separation(harmony_directional(make_grads("none", seed=s, benign_cos=bc)), MAL)
                for s in range(15)]
        assert abs(np.mean(seps)) < 0.08, f"false positives at benign_cos={bc}"


def test_signals_are_bounded_and_finite():
    """No NaN, no inf, always in [0,1]. v13's symmetric KL was unbounded."""
    for atk in ("none", "sign_flip", "scale", "random", "backdoor", "ipm"):
        g = make_grads(atk, seed=11)
        for fn in (harmony_directional, harmony_alignment, harmony_magnitude, harmony_absolute):
            v = fn(g)
            assert np.all(np.isfinite(v)), f"{fn.__name__} produced NaN/inf on {atk}"
            assert v.min() >= -1e-9 and v.max() <= 1.0 + 1e-9, f"{fn.__name__} out of [0,1] on {atk}"


def test_jsd_is_bounded_and_finite_with_zero_bins():
    """
    Symmetric KL (v13) diverges when a bin is zero in one distribution. JSD
    cannot: the mixture M is nonzero wherever either P or Q is.
    """
    P = np.array([0.5, 0.5, 0.0, 0.0])
    Q = np.array([0.0, 0.0, 0.5, 0.5])
    j = jensen_shannon(P, Q)
    assert np.isfinite(j)
    assert 0.0 <= j <= np.log(2.0) + 1e-9
    assert j == pytest.approx(np.log(2.0), abs=1e-6)   # maximally different


# =====================================================================
#  TEMPORAL / BACKDOOR
# =====================================================================

def test_temporal_abstains_during_warmup():
    """
    A signal with no information yet must return NEUTRAL trust (1.0), not low
    trust. Returning low trust during warmup quarantines the whole cohort and
    collapses training -- the v13 failure.
    """
    t = TemporalHarmonyTracker(K, window=12, min_rounds=4)
    t.update(make_grads("backdoor", seed=0))
    assert np.allclose(t.scores(), 1.0)
    assert not t.is_warm()


def test_temporal_detects_persistent_backdoor():
    """
    Backdoor is invisible to single-round geometry but persists temporally.
    The attacker must re-inject the same direction every round or SGD forgets it.
    """
    rng = np.random.default_rng(0)
    bd = rng.normal(0, 1, D); bd /= np.linalg.norm(bd)   # FIXED across rounds
    t = TemporalHarmonyTracker(K, window=12, min_rounds=4)
    for r in range(12):
        t.update(make_grads("backdoor", seed=100 + r, eps=0.8, backdoor_dir=bd))
    assert t.is_warm()
    sep = separation(t.scores(), MAL)
    assert sep > 0.15, f"temporal must detect a persistent backdoor; got {sep:.3f}"


def test_temporal_no_false_positive_on_clean():
    """Honest clients' residuals decorrelate; they must sit at the noise floor."""
    t = TemporalHarmonyTracker(K, window=12, min_rounds=4)
    for r in range(12):
        t.update(make_grads("none", seed=200 + r))
    assert abs(separation(t.scores(), MAL)) < 0.06
    assert t.scores().min() > 0.80, "clean clients must retain high trust"


# =====================================================================
#  FUSION CONTRACTS
# =====================================================================

def test_fusion_rejects_wrong_convention():
    """Every signal must be TRUST (high=good) in [0,1]. Enforced, not trusted."""
    with pytest.raises(ValueError, match="trust convention"):
        validate_signal_matrix({"bad": np.array([-0.5] * K)}, K)
    with pytest.raises(ValueError, match="trust convention"):
        validate_signal_matrix({"bad": np.array([3.0] * K)}, K)


def test_fusion_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        validate_signal_matrix({"bad": np.full(K, np.nan)}, K)


def test_fusion_is_monotone():
    """Improving any signal must never decrease fused trust."""
    rng = np.random.default_rng(0)
    M = rng.uniform(0.1, 0.9, (5, 6))
    base = geometric_fusion(M)
    M2 = M.copy(); M2[:, 2] = np.minimum(M2[:, 2] + 0.1, 1.0)
    assert np.all(geometric_fusion(M2) >= base - 1e-12)


def test_fusion_deterministic_column_order():
    """Dict iteration order must not change the result. Sorted names guarantee it."""
    a = {"z": np.full(K, 0.9), "a": np.full(K, 0.2)}
    b = {"a": np.full(K, 0.2), "z": np.full(K, 0.9)}
    _, Ma = validate_signal_matrix(a, K)
    _, Mb = validate_signal_matrix(b, K)
    assert np.allclose(geometric_fusion(Ma), geometric_fusion(Mb))


# =====================================================================
#  PROXIMITY + FULL ENGINE
# =====================================================================

def test_proximity_detects_scale_outliers():
    """Proximity must flag high-distance clients (scale attack pushes them far)."""
    from ehtf.core.entropy import harmony_proximity
    g = make_grads("scale", seed=2)
    s = harmony_proximity(g, n_byzantine=NM)
    assert separation(s, MAL) > 0.15, "proximity must catch scale outliers"


def test_proximity_no_false_positive_clean():
    from ehtf.core.entropy import harmony_proximity
    g = make_grads("none", seed=4)
    s = harmony_proximity(g, n_byzantine=NM)
    assert abs(separation(s, MAL)) < 0.1


def test_full_engine_downweights_attackers():
    """End-to-end: the engine must give attackers less weight than benign clients."""
    from ehtf.core.engine import TrustEngine, EHTConfig
    cfg = EHTConfig(enabled_signals=("align", "dir", "mag"), warmup_rounds=0)
    eng = TrustEngine(K, cfg)
    for _ in range(3):
        rep = eng.compute(make_grads("sign_flip", seed=7))
    assert rep.weights[:NM].sum() < rep.weights[NM:].sum(), "attackers must be downweighted"


def test_engine_raises_on_nan_gradients():
    """A NaN gradient is a bug to surface, not an attack to silently absorb."""
    from ehtf.core.engine import TrustEngine
    eng = TrustEngine(K)
    g = make_grads("none", seed=0)
    g[0] = g[0] * np.nan
    with pytest.raises(ValueError, match="NaN"):
        eng.compute(g)


def test_engine_never_returns_uniform_under_attack():
    """The v13 no-op guard, at the engine level."""
    from ehtf.core.engine import TrustEngine, EHTConfig
    eng = TrustEngine(K, EHTConfig(warmup_rounds=0))
    for _ in range(5):
        rep = eng.compute(make_grads("sign_flip", seed=1))
    assert not np.allclose(rep.weights, 1.0 / K, atol=1e-3)
