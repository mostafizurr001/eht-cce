"""
Aggregator registry for the EHT-CCE evaluation study.
=====================================================

Everything the study compares lives behind one interface:

    agg = make_aggregator(spec, K, f, proto)
    upd = agg.aggregate(G)          # (K,d) -> (d,)
    agg.last_info()                 # per-client trust / cce / coh / flagged
    agg.defence_info()              # what a threshold-aware adversary may know

`spec` is a name with optional pipe-separated overrides, e.g.

    "EHT-CCE"
    "EHT-CCE|dead=0.6|full=0.99"
    "EHT-CCE|signals=align,dir,mag,prox"        (leave-one-out ablation)
    "EHT-CCE|w_cce=1.0"
    "EHT-CCE|coh=max|thr=adaptive|xround=0.8"   (the proposed repairs)

so every ablation row is a string in a results file rather than a separate
code path.

CONTENTS
--------
published baselines : FedAvg, Median, Krum, MultiKrum, TrimmedMean
published engines   : EHT-v3 (no CCE), EHT-CCE (the paper's method)
added baselines     : FoolsGold, Bulyan, DnC, FLAME, FLTrust*
CCE repairs         : coh=max, thr=adaptive, xround=beta

* FLTrust requires a clean server-side root dataset, an assumption none of the
  other methods make.  It is included, clearly marked as advantaged, because a
  measured upper reference is more useful than a paragraph of speculation.
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional

from experiments.fastmath import patch as _patch
_patch()
from experiments import fastsignals as _fs
_fs.patch()

from ehtf.core.entropy import (
    harmony_alignment, harmony_directional, harmony_magnitude,
    harmony_proximity, _as_matrix, _EPS,
)
from ehtf.core.fusion import geometric_fusion, validate_signal_matrix
from ehtf_pro.coherence import harmony_coherence
from ehtf_pro.aggregate import (
    self_correcting_reference, alignment_to_reference, weighted_geometric_median,
)
from ehtf_pro.engine import EHTCCEEngine, EHTCCEConfig


# =====================================================================
#  Generalised clique coherence (the statistic CCE thresholds)
# =====================================================================

def clique_coherence(U: np.ndarray, f: int, mode: str = "mean") -> np.ndarray:
    """Per-client clique coherence from unit-normalised rows U.

    mode="mean"  published CCE: mean cosine to the f-1 most similar peers.
    mode="max"   REPAIR: max over clique sizes s=1..f-1 of the mean cosine to
                 the s most similar peers.  The published statistic averages
                 over exactly f-1 neighbours, so a clique SMALLER than f is
                 diluted by the honest neighbours that pad the average out to
                 f-1 -- which is precisely what the split-clique and
                 fewer-than-f-colluders attacks exploit.  Maximising over s
                 removes the dilution at the cost of looking at the single
                 closest peer, so its false-positive behaviour depends on the
                 honest TOP-1 cosine, which this study measures directly.
    """
    K = U.shape[0]
    S = _fs.gram(U).copy()
    np.fill_diagonal(S, -np.inf)
    topk = max(1, min(f - 1, K - 1))
    Ssort = np.sort(S, axis=1)[:, ::-1]             # descending
    if mode == "mean":
        return Ssort[:, :topk].mean(axis=1)
    if mode == "max":
        csum = np.cumsum(Ssort[:, :topk], axis=1)
        means = csum / np.arange(1, topk + 1)[None, :]
        return means.max(axis=1)
    raise ValueError(f"unknown coherence mode: {mode}")


def coherence_trust(G: np.ndarray, f: int, dead: float = 0.70, full: float = 0.95,
                    mode: str = "mean", thr: str = "absolute",
                    kappa: float = 6.0, floor: float = 0.30,
                    ceiling: float = 0.98, margin: float = 0.25):
    """CCE trust in [0,1] (high = trustworthy) plus the raw coherence.

    thr="absolute"
        The published rule: a fixed dead-zone [dead, full] on the clique
        coherence, justified by the claim that honest non-IID gradients never
        reach pairwise cosine 0.6.  This study measures that claim and finds it
        fails in BOTH directions, which is what the alternative below is for:

          * too LOOSE on cohesive cohorts.  On Fashion-MNIST the honest clique
            coherence reaches 0.84 with no attacker present, so the signal
            fires on benign clients (measured clean-round false-positive rate
            5.2% at the published alpha=0.3, 15.1% at alpha=10).
          * too TIGHT on diverse cohorts.  On MNIST at alpha=0.3 honest clique
            coherence peaks at 0.41, so an attacker only has to cap its clique
            cosine at 0.65 to sit in the dead zone and take zero penalty --
            while still being a 0.24-wide outlier from the honest population.

    thr="adaptive"
        REPAIR: calibrate against the round's OWN coherence distribution
        instead of a constant.

            dead_eff = clip(med + max(kappa*MAD, margin), floor, ceiling)
            full_eff = dead_eff + (full - dead)

        where med/MAD are the median and scaled MAD of the per-client clique
        coherence.  Three properties matter:

        1. It is robust to the attackers it is looking for.  With f < K/2 the
           median coherence is an honest client's, so a clique cannot drag the
           calibration to cover itself.
        2. `margin` answers the objection the paper raises against relative
           calibration -- that it "would manufacture a most-coherent client
           every round".  A client is only penalised once it sits `margin`
           ABOVE the cohort median, so a clean, tightly-packed cohort flags
           nobody.  That objection is fatal to min-max normalisation, not to a
           median/MAD rule with a floor.
        3. `ceiling` < 1 keeps a genuine near-identical clique detectable no
           matter how cohesive the honest cohort is.

        `kappa` and `floor` are chosen on VALIDATION seeds against clean-round
        false-positive rate and detector AUC -- never test accuracy (see
        pick_repair_params.py).  `margin` and `ceiling` are fixed by the two
        structural arguments above, not swept.
    """
    K = G.shape[0]
    if K < 3:
        return np.ones(K), np.zeros(K)
    U, _n = _fs.unit_rows(np.ascontiguousarray(G, dtype=np.float64))
    coh = clique_coherence(U, f, mode)

    if thr == "adaptive":
        med = float(np.median(coh))
        mad = 1.4826 * float(np.median(np.abs(coh - med)))
        dead_eff = float(np.clip(med + max(kappa * mad, margin), floor, ceiling))
        full_eff = dead_eff + (full - dead)
    else:
        dead_eff, full_eff = dead, full
    full_eff = min(max(full_eff, dead_eff + 1e-6), 0.999999)

    frac = np.clip((coh - dead_eff) / (full_eff - dead_eff), 0.0, 1.0)
    return np.clip(1.0 - frac, 0.0, 1.0), coh


# =====================================================================
#  Base class
# =====================================================================

class Aggregator:
    name = "base"

    def __init__(self, K, f, proto=None, **kw):
        self.K, self.f, self.proto = K, int(f), proto
        self._info: Dict[str, Optional[np.ndarray]] = {}

    def aggregate(self, G): raise NotImplementedError

    def last_info(self):
        return self._info

    def defence_info(self):
        return {"cce_dead": 0.70, "cce_full": 0.95, "f_assumed": self.f}

    # helper: record a suspicion ranking + hard flags for detector scoring
    def _record(self, trust=None, cce=None, coh=None, flagged=None):
        self._info = {"trust": trust, "cce": cce, "coh": coh, "flagged": flagged}


# =====================================================================
#  Published baselines
# =====================================================================

class FedAvg(Aggregator):
    def aggregate(self, G):
        self._record()
        return G.mean(0)


class Median(Aggregator):
    def aggregate(self, G):
        self._record()
        return np.median(G, axis=0)


def _krum_scores(G, f):
    K = len(G)
    n_sel = max(1, K - f - 2)
    sq = np.sum(G ** 2, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (G @ G.T)
    np.fill_diagonal(D2, np.inf)
    return np.array([float(np.sort(D2[i][np.isfinite(D2[i])])[:n_sel].sum())
                     for i in range(K)])


class Krum(Aggregator):
    def aggregate(self, G):
        s = _krum_scores(G, self.f)
        flag = np.ones(len(G), bool)
        flag[int(np.argmin(s))] = False
        self._record(trust=-s, flagged=flag)
        return G[int(np.argmin(s))]


class MultiKrum(Aggregator):
    def aggregate(self, G):
        s = _krum_scores(G, self.f)
        keep = np.argsort(s)[: len(G) - self.f]
        flag = np.ones(len(G), bool); flag[keep] = False
        self._record(trust=-s, flagged=flag)
        return G[keep].mean(0)


class TrimmedMean(Aggregator):
    def aggregate(self, G):
        K = len(G); t = max(1, int(0.2 * K))
        self._record()
        return np.sort(G, axis=0)[t: K - t].mean(0)


# =====================================================================
#  Added baselines
# =====================================================================

class FoolsGold(Aggregator):
    """Fung et al., RAID 2020 -- the closest similarity-based prior idea.

    Penalises clients whose HISTORICAL update directions are mutually similar,
    with the 'pardoning' correction.  The contrast with CCE is the point: it
    accumulates history and uses a fully relative similarity, where CCE reads a
    single round against an absolute dead-zone.
    """
    def __init__(self, K, f, proto=None, **kw):
        super().__init__(K, f, proto)
        self.H = None

    def aggregate(self, G):
        if self.H is None:
            self.H = np.zeros_like(G)
        self.H += G
        n = np.linalg.norm(self.H, axis=1, keepdims=True)
        n = np.where(n < _EPS, 1.0, n)
        U = self.H / n
        cs = U @ U.T
        np.fill_diagonal(cs, 0.0)
        v = cs.max(axis=1)
        # pardoning
        K = len(G)
        for i in range(K):
            for j in range(K):
                if i != j and v[j] > v[i] and v[j] > _EPS:
                    cs[i, j] *= v[i] / v[j]
        wv = 1.0 - cs.max(axis=1)
        wv = np.clip(wv, 0.0, 1.0)
        mx = wv.max()
        if mx > _EPS:
            wv = wv / mx
        wv[wv == 1.0] = 0.99
        wv = np.clip(wv, 1e-6, 1 - 1e-6)
        wv = np.log(wv / (1 - wv)) + 0.5
        wv = np.clip(wv, 0.0, 1.0)
        self._record(trust=wv, flagged=(wv <= 1e-9))
        if wv.sum() < _EPS:
            return G.mean(0)
        return (wv[:, None] * G).sum(0) / wv.sum()


class Bulyan(Aggregator):
    """El Mhamdi et al., ICML 2018.

    APPLICABILITY: Bulyan is only defined for K >= 4f+3.  At the paper's
    headline setting (K=20, f=6) that is 27 > 20, so Bulyan is NOT APPLICABLE
    and this class says so rather than silently running a degraded variant.
    It is therefore reported only where the inequality holds (low Byzantine
    ratios, and the larger-K cohorts).
    """
    @staticmethod
    def applicable(K, f):
        return K >= 4 * f + 3

    def aggregate(self, G):
        K = len(G); f = self.f
        if not self.applicable(K, f):
            raise NotApplicable(f"Bulyan requires K>=4f+3 (K={K}, f={f})")
        theta = K - 2 * f

        # Bulyan's selection phase runs Krum theta times on a shrinking subset.
        # Done literally that recomputes the (K x d) Gram on every iteration --
        # at K=50, d=1e5 that is 40 Grams per round and 99 s per run, which made
        # Bulyan the single most expensive cell in the whole study. The pairwise
        # squared-distance matrix does not change as clients are removed, so it
        # is computed ONCE and the shrinking subsets index into it. Identical
        # output, checked against the literal version in test_equivalence.py.
        sq = np.sum(G ** 2, axis=1)
        D2 = sq[:, None] + sq[None, :] - 2.0 * (G @ G.T)

        sel = []
        alive = np.ones(K, bool)
        for _ in range(theta):
            sub = np.where(alive)[0]
            D = D2[np.ix_(sub, sub)].copy()
            np.fill_diagonal(D, np.inf)
            n_sel = max(1, len(sub) - f - 2)
            s = np.array([float(np.sort(D[i][np.isfinite(D[i])])[:n_sel].sum())
                          for i in range(len(sub))])
            pick = sub[int(np.argmin(s))]
            sel.append(pick)
            alive[pick] = False
        S = G[np.array(sel)]
        beta = max(1, theta - 2 * f)
        med = np.median(S, axis=0)
        order = np.argsort(np.abs(S - med), axis=0)[:beta]
        out = np.take_along_axis(S, order, axis=0).mean(0)
        flag = np.ones(K, bool); flag[np.array(sel)] = False
        self._record(flagged=flag)
        return out


class DnC(Aggregator):
    """Divide-and-Conquer spectral filter (Shejwalkar & Houmansadr, NDSS 2021).

    Projects the centred updates on their top singular direction and removes
    the c*f largest outlier scores.  This is the clustering/spectral family the
    review asked for, and the natural competitor to a coherence signal.
    """
    def __init__(self, K, f, proto=None, niters=5, sub_dim=10000, c=1.0, **kw):
        super().__init__(K, f, proto)
        self.niters, self.sub_dim, self.c = int(niters), int(sub_dim), float(c)
        self.rng = np.random.default_rng(0)

    def aggregate(self, G):
        K, d = G.shape
        nrem = min(K - 1, int(self.c * self.f))
        votes = np.zeros(K)
        for _ in range(self.niters):
            idx = self.rng.choice(d, min(self.sub_dim, d), replace=False)
            Gs = G[:, idx]
            mu = Gs.mean(0)
            Gc = Gs - mu
            # top right singular vector via the small Gram matrix
            M = Gc @ Gc.T
            w, V = np.linalg.eigh(M)
            u = V[:, -1]
            v = Gc.T @ u
            nv = np.linalg.norm(v)
            if nv < _EPS:
                continue
            v /= nv
            s = (Gc @ v) ** 2
            votes[np.argsort(s)[::-1][:nrem]] += 1
        keep = np.argsort(votes)[: K - nrem]
        flag = np.ones(K, bool); flag[keep] = False
        self._record(trust=-votes, flagged=flag)
        return G[keep].mean(0)


class FLAME(Aggregator):
    """Nguyen et al., USENIX Security 2022 -- HDBSCAN on cosine distance,
    norm-median clipping, and differential noise."""
    def __init__(self, K, f, proto=None, lam=0.001, **kw):
        super().__init__(K, f, proto)
        self.lam = float(lam)
        self.rng = np.random.default_rng(0)

    def aggregate(self, G):
        from sklearn.cluster import HDBSCAN
        K = len(G)
        n = np.linalg.norm(G, axis=1, keepdims=True)
        n = np.where(n < _EPS, 1.0, n)
        U = G / n
        D = np.clip(1.0 - U @ U.T, 0.0, 2.0)
        np.fill_diagonal(D, 0.0)
        try:
            lab = HDBSCAN(min_cluster_size=K // 2 + 1, min_samples=1,
                          metric="precomputed",
                          allow_single_cluster=True).fit_predict(D)
        except Exception:
            lab = np.zeros(K, int)
        if (lab >= 0).sum() == 0:
            keep = np.arange(K)
        else:
            vals, cnt = np.unique(lab[lab >= 0], return_counts=True)
            keep = np.where(lab == vals[int(np.argmax(cnt))])[0]
        norms = np.linalg.norm(G, axis=1)
        e = float(np.median(norms))
        Gc = G.copy()
        for i in keep:
            if norms[i] > e and norms[i] > _EPS:
                Gc[i] = G[i] * (e / norms[i])
        out = Gc[keep].mean(0)
        out = out + self.rng.normal(0, self.lam * e, size=out.shape)
        flag = np.ones(K, bool); flag[keep] = False
        self._record(flagged=flag)
        return out


class FLTrust(Aggregator):
    """Cao et al., NDSS 2021.  REQUIRES a clean server-side root dataset --
    an assumption no other method here makes.  Reported separately and marked
    as advantaged."""
    def __init__(self, K, f, proto=None, n_root=100, **kw):
        super().__init__(K, f, proto)
        self.n_root = int(n_root)
        self._P = None
        self._root = None

    def set_server_state(self, P, root):
        self._P, self._root = P, root

    def aggregate(self, G):
        if self._root is None:
            raise NotApplicable("FLTrust needs a root dataset (set_server_state)")
        from experiments.core import gradient
        Xr, yr = self._root
        g0 = gradient(self._P, Xr, yr)
        n0 = np.linalg.norm(g0)
        if n0 < _EPS:
            self._record()
            return G.mean(0)
        gn = np.linalg.norm(G, axis=1)
        gn_s = np.where(gn < _EPS, 1.0, gn)
        ts = np.maximum((G @ g0) / (gn_s * n0), 0.0)
        Gn = G * (n0 / gn_s)[:, None]
        self._record(trust=ts, flagged=(ts <= _EPS))
        if ts.sum() < _EPS:
            return np.zeros_like(g0)
        return (ts[:, None] * Gn).sum(0) / ts.sum()


class NotApplicable(Exception):
    """Raised when a method's stated precondition does not hold."""


# =====================================================================
#  EHT engines (published + configurable variants)
# =====================================================================

class EHTEngine(Aggregator):
    """Configurable EHT trust engine.

    With default options this is byte-for-byte the published EHT-CCE pipeline;
    `test_equivalence.py` asserts it matches `EHTCCEEngine` exactly on random
    input, so the ablation switches cannot silently drift from the method the
    paper describes.
    """
    def __init__(self, K, f, proto=None,
                 signals=("align", "dir", "mag", "prox", "cce"),
                 w_align=2.0, w_dir=1.0, w_mag=1.0, w_prox=3.0, w_cce=3.0,
                 delta=0.05, dead=0.70, full=0.95, clip_factor=2.0,
                 coh_mode="mean", thr="absolute", kappa=6.0, floor=0.30,
                 ceiling=0.98, margin=0.25,
                 xround=0.0, geom=False, corrected=False, **kw):
        super().__init__(K, f, proto)
        self.signals = tuple(signals)
        self.w = {"align": w_align, "dir": w_dir, "mag": w_mag,
                  "prox": w_prox, "cce": w_cce}
        self.delta, self.dead, self.full = delta, dead, full
        self.clip_factor = clip_factor
        self.coh_mode, self.thr, self.kappa, self.floor = coh_mode, thr, kappa, floor
        self.ceiling, self.margin = ceiling, margin
        self.xround = float(xround)
        self.geom, self.corrected = bool(geom), bool(corrected)
        self.H = None                       # cross-round EMA state

    def defence_info(self):
        info = {"cce_dead": self.dead, "cce_full": self.full, "f_assumed": self.f}
        if self.thr == "adaptive":
            # An adversary that knows the RECALIBRATION MECHANISM (not just the
            # published constant) can compute this round's actual effective
            # threshold rather than aiming at the stale 0.70. We expose the
            # parameters needed to do that only when the defence is actually
            # running the adaptive rule, so `threshold_aware_oracle` degrades
            # to plain `threshold_aware` against the absolute-threshold engine.
            info.update(thr=self.thr, kappa=self.kappa, floor=self.floor,
                        ceiling=self.ceiling, margin=self.margin,
                        coh_mode=self.coh_mode)
        return info

    def _cce(self, G):
        if self.xround > 0.0:
            # REPAIR: cross-round coherence.  Independent per-round noise added
            # to hide a shared malicious component averages down as 1/sqrt(T),
            # while the malicious component itself must persist to accumulate
            # damage.  Honest clients also share the descent direction, so this
            # raises honest coherence too -- the measured question is which
            # rises faster.
            if self.H is None:
                self.H = G.copy()
            else:
                self.H = self.xround * self.H + (1.0 - self.xround) * G
            src = self.H
        else:
            src = G
        return coherence_trust(src, self.f, self.dead, self.full,
                               self.coh_mode, self.thr, self.kappa, self.floor,
                               self.ceiling, self.margin)

    def compute_trust(self, G):
        K = len(G)
        # Hand the (K,d) matrix through directly: `_as_matrix` short-circuits on
        # it, so the five signal functions share one buffer instead of stacking
        # five private copies per round, and the Gram/unit-row memos in
        # `fastsignals` then see one identity per round instead of five.
        Gl = np.ascontiguousarray(G, dtype=np.float64)
        _fs.new_round()
        cce_vec, coh = None, None
        avail = {}
        if "align" in self.signals:
            if self.corrected:
                ref, _ = self_correcting_reference(Gl, self.f)
                avail["align"] = alignment_to_reference(Gl, ref)
            else:
                avail["align"] = harmony_alignment(Gl)
        if "dir" in self.signals:
            avail["dir"] = harmony_directional(Gl)
        if "mag" in self.signals:
            avail["mag"] = harmony_magnitude(Gl)
        if "prox" in self.signals:
            avail["prox"] = harmony_proximity(Gl, self.f)
        if "cce" in self.signals:
            cce_vec, coh = self._cce(G)
            avail["cce"] = cce_vec
        names, M = validate_signal_matrix(avail, K)
        w = np.array([self.w[n] for n in names], dtype=np.float64)
        fused = geometric_fusion(M, weights=w, delta=self.delta)
        return fused, cce_vec, coh

    def aggregate(self, G):
        K = len(G)
        fused, cce_vec, coh = self.compute_trust(G)

        norms = np.linalg.norm(G, axis=1)
        medn = float(np.median(norms))
        Gc = G.copy()
        if medn >= _EPS:
            for i in range(K):
                thr = self.clip_factor * medn * max(float(fused[i]), 0.1)
                if norms[i] > thr:
                    Gc[i] = G[i] * (thr / norms[i])

        keep = np.argsort(fused)[::-1][: K - self.f]
        flag = np.ones(K, bool); flag[keep] = False
        self._record(trust=fused, cce=cce_vec, coh=coh, flagged=flag)

        wk = fused[keep]
        if wk.sum() < _EPS:
            raise TrustCollapse("surviving clients carry zero total trust")
        if self.geom:
            return weighted_geometric_median(Gc[keep], wk)
        wk = wk / wk.sum()
        return (wk[:, None] * Gc[keep]).sum(0)


class TrustCollapse(RuntimeError):
    pass


class CCEOnly(Aggregator):
    """CCE as the ONLY trust signal, with the same gate/clip/aggregate tail.
    Isolates how much of the published result the contribution carries alone."""
    def __init__(self, K, f, proto=None, dead=0.70, full=0.95,
                 coh_mode="mean", thr="absolute", kappa=6.0, floor=0.30,
                 ceiling=0.98, margin=0.25, clip_factor=2.0, **kw):
        super().__init__(K, f, proto)
        self.dead, self.full = dead, full
        self.coh_mode, self.thr, self.kappa, self.floor = coh_mode, thr, kappa, floor
        self.ceiling, self.margin = ceiling, margin
        self.clip_factor = clip_factor

    def defence_info(self):
        return {"cce_dead": self.dead, "cce_full": self.full, "f_assumed": self.f}

    def aggregate(self, G):
        K = len(G)
        cce, coh = coherence_trust(G, self.f, self.dead, self.full,
                                   self.coh_mode, self.thr, self.kappa,
                                   self.floor, self.ceiling, self.margin)
        fused = np.clip(cce, 0.05, 1.0)          # same domain floor as fusion
        norms = np.linalg.norm(G, axis=1)
        medn = float(np.median(norms))
        Gc = G.copy()
        if medn >= _EPS:
            for i in range(K):
                t = self.clip_factor * medn * max(float(fused[i]), 0.1)
                if norms[i] > t:
                    Gc[i] = G[i] * (t / norms[i])
        keep = np.argsort(fused)[::-1][: K - self.f]
        flag = np.ones(K, bool); flag[keep] = False
        self._record(trust=fused, cce=cce, coh=coh, flagged=flag)
        wk = fused[keep]; wk = wk / wk.sum()
        return (wk[:, None] * Gc[keep]).sum(0)


# =====================================================================
#  Spec parsing / factory
# =====================================================================

_BASE = {
    "FedAvg": FedAvg, "Median": Median, "Krum": Krum, "MultiKrum": MultiKrum,
    "TrimmedMean": TrimmedMean, "FoolsGold": FoolsGold, "Bulyan": Bulyan,
    "DnC": DnC, "FLAME": FLAME, "FLTrust": FLTrust, "CCE-only": CCEOnly,
}

_FLOAT_KEYS = {"w_align", "w_dir", "w_mag", "w_prox", "w_cce", "delta", "dead",
               "full", "clip_factor", "kappa", "floor", "ceiling", "margin",
               "xround", "lam", "c"}
_INT_KEYS = {"niters", "sub_dim", "n_root"}
_BOOL_KEYS = {"geom", "corrected"}


def parse_spec(spec: str):
    parts = spec.split("|")
    name = parts[0]
    kw = {}
    for p in parts[1:]:
        if not p:
            continue
        k, _, v = p.partition("=")
        k = k.strip()
        if k == "signals":
            kw["signals"] = tuple(x for x in v.split(",") if x)
        elif k == "coh":
            kw["coh_mode"] = v
        elif k == "thr":
            kw["thr"] = v
        elif k in _BOOL_KEYS:
            kw[k] = v.lower() in ("1", "true", "yes", "on")
        elif k in _INT_KEYS:
            kw[k] = int(v)
        elif k in _FLOAT_KEYS:
            kw[k] = float(v)
        else:
            kw[k] = v
    return name, kw


def make_aggregator(spec: str, K: int, f: int, proto=None):
    name, kw = parse_spec(spec)
    if name in _BASE:
        return _BASE[name](K, f, proto, **kw)
    if name == "EHT-CCE":
        return EHTEngine(K, f, proto, **kw)
    if name == "EHT-v3":
        kw.setdefault("signals", ("align", "dir", "mag", "prox"))
        return EHTEngine(K, f, proto, **kw)
    if name == "EHT-CCE-geom":
        kw["geom"] = True
        return EHTEngine(K, f, proto, **kw)
    if name == "EHT-CCE-corrected":
        kw["corrected"] = True
        return EHTEngine(K, f, proto, **kw)
    raise KeyError(f"unknown aggregator spec: {spec}")


def applicable(spec: str, K: int, f: int) -> bool:
    name, _ = parse_spec(spec)
    if name == "Bulyan":
        return Bulyan.applicable(K, f)
    return True
