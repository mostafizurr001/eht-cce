import numpy as np

from ehtf_pro.engine import EHTCCEEngine, EHTCCEConfig


def _make_round(seed, K=20, d=300, f=6):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, d)
    G = [base + rng.normal(0, 2, d) for _ in range(K)]
    mu = np.mean([G[k] for k in range(f, K)], axis=0)
    sd = np.std([G[k] for k in range(f, K)], axis=0)
    for k in range(f):
        G[k] = mu - 1.5 * sd
    return np.stack(G), f


def test_cce_signal_changes_attack_filtering():
    G, f = _make_round(0)

    eng_full = EHTCCEEngine(len(G), EHTCCEConfig(n_byzantine=f))
    eng_full.aggregate([G[i] for i in range(len(G))])
    full_weights = eng_full.reports[-1].weights[:f].sum()
    full_kept = int(eng_full.reports[-1].kept[f:].sum())

    eng_without_cce = EHTCCEEngine(
        len(G),
        EHTCCEConfig(n_byzantine=f, enabled_signals=("align", "dir", "mag", "prox")),
    )
    eng_without_cce.aggregate([G[i] for i in range(len(G))])
    no_cce_weights = eng_without_cce.reports[-1].weights[:f].sum()
    no_cce_kept = int(eng_without_cce.reports[-1].kept[f:].sum())

    assert full_weights < no_cce_weights, "CCE should reduce attacker weight when present"
    assert full_kept >= no_cce_kept, "CCE should preserve at least as many benign clients"
