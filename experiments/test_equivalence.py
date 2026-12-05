"""Guard: the configurable study engine must reproduce the published ones EXACTLY.

If these fail, every ablation number in the study is measuring a different
method from the one the paper describes.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.fastmath import patch, verify
patch()
from experiments.aggregators import make_aggregator
from ehtf_pro.engine import EHTCCEEngine, EHTCCEConfig
import benchmark_mnist as bm


def _cohort(seed=0, K=20, d=4096, clique=6):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, d)
    rows = [base * 0.15 + rng.normal(0, 1, d) for _ in range(K - clique)]
    rows += [base + rng.normal(0, 0.01, d) for _ in range(clique)]
    G = np.stack(rows) * np.linspace(0.4, 2.5, K)[:, None]
    return G


def main():
    ok = True
    for s in range(3):
        print("fastmath", s, verify(s, d=8192))
        ok &= verify(s, d=8192)["ok"]

    for seed in range(4):
        G = _cohort(seed)
        f = 6
        ref = EHTCCEEngine(len(G), EHTCCEConfig(n_byzantine=f))
        a_ref = ref.aggregate([G[i] for i in range(len(G))])
        a_new = make_aggregator("EHT-CCE", len(G), f).aggregate(G)
        e1 = float(np.max(np.abs(a_ref - a_new)))
        v3_ref = bm.agg_eht_v3(G, f)
        v3_new = make_aggregator("EHT-v3", len(G), f).aggregate(G)
        e2 = float(np.max(np.abs(v3_ref - v3_new)))
        gm_ref = bm._agg(G, f, corrected=False, geom=True)
        gm_new = make_aggregator("EHT-CCE-geom|signals=align,dir,mag,prox",
                                 len(G), f).aggregate(G)
        e3 = float(np.max(np.abs(gm_ref - gm_new)))
        pro_ref = bm.agg_eht_pro(G, f)
        pro_new = make_aggregator("EHT-CCE-corrected|signals=align,dir,mag,prox",
                                  len(G), f).aggregate(G)
        e4 = float(np.max(np.abs(pro_ref - pro_new)))
        print(f"seed {seed}: EHT-CCE {e1:.2e}  EHT-v3 {e2:.2e}  geom {e3:.2e}  corrected {e4:.2e}")
        ok &= max(e1, e2, e3, e4) < 1e-12

    print("EQUIVALENCE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
