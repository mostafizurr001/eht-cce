"""
EHT-CCE trust engine — the canonical, stateful implementation.
==============================================================

THIS is the aggregator that produces the published EHT-CCE results. The
benchmark harness calls it directly (it does not reimplement the logic), so the
class that is documented and tested is the class that generates every number.

It fuses FIVE calibrated trust signals, all in [0,1] with HIGH = trustworthy:

    align  -- cosine alignment to the robust (geometric-median) consensus
    dir    -- directional entropy-harmony field (sign/scale-aware)
    mag    -- robust gradient-magnitude deviation
    prox   -- Krum-style centrality
    cce    -- Cross-Client Coherence Entropy  <-- THE CONTRIBUTION

via the annihilation-proof weighted geometric mean, excludes the bottom-f by
fused trust, applies trust-scaled norm clipping, and aggregates a trust-weighted
mean of the survivors.

WHY A TRUST-EXCLUDED MEAN AND NOT A GEOMETRIC MEDIAN
----------------------------------------------------
A weighted geometric median was implemented and REJECTED (see aggregate.py and
METHODS.md §5): it collapses on ALIE because colluding attackers form the single
densest cluster and Weiszfeld homes onto density. A trust-EXCLUDED mean dilutes
a missed attacker across the K-f honest votes instead. The geometric-median path
is retained as a defaulted-off switch for reproducibility of that negative result.

WHY align USES THE SINGLE-PASS (v3) REFERENCE
---------------------------------------------
A self-correcting two-pass reference was implemented and REJECTED on real data
(+4pp synthetic, -2.6pp real MNIST). Retained as a defaulted-off switch. The
EHT-CCE win comes entirely from the CCE signal, cleanly isolated.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ehtf.core.entropy import (
    harmony_alignment, harmony_directional, harmony_magnitude,
    harmony_proximity, _as_matrix, _EPS,
)
from ehtf.core.fusion import geometric_fusion, validate_signal_matrix
from ehtf_pro.coherence import harmony_coherence
from ehtf_pro.aggregate import (
    self_correcting_reference, alignment_to_reference, weighted_geometric_median,
)


@dataclass
class EHTCCEConfig:
    # signal weights (exponents in the log-space geometric fusion) -------
    w_align: float = 2.0
    w_dir:   float = 1.0
    w_mag:   float = 1.0
    w_prox:  float = 3.0
    w_cce:   float = 3.0     # equal to prox: decisive when it fires, silent otherwise

    delta:   float = 0.05    # fusion domain floor (bounds worst-case single-signal penalty)
    n_byzantine: int = 0     # estimated adversary count f (standard "known f" assumption)

    # CCE dead-zone (absolute cosine; NOT tuned on test accuracy) --------
    cce_dead: float = 0.70
    cce_full: float = 0.95

    # aggregation --------------------------------------------------------
    clip_factor: float = 2.0

    # REJECTED ideas, retained as reproducible ablation switches (default OFF)
    use_geometric_median: bool = False
    use_corrected_reference: bool = False

    enabled_signals: Tuple[str, ...] = ("align", "dir", "mag", "prox", "cce")


@dataclass
class RoundReport:
    round: int
    signals: Dict[str, np.ndarray]
    fused: np.ndarray
    kept: np.ndarray          # bool mask of clients that survived the gate
    weights: np.ndarray       # aggregation weights over ALL clients (0 for excluded)


class EHTCCEEngine:
    """Stateful EHT-CCE aggregator. One instance per FL run."""

    def __init__(self, num_clients: int, config: Optional[EHTCCEConfig] = None):
        self.K = int(num_clients)
        self.cfg = config or EHTCCEConfig()
        self._round = 0
        self.reports: List[RoundReport] = []

        unknown = set(self.cfg.enabled_signals) - {"align", "dir", "mag", "prox", "cce"}
        if unknown:
            raise ValueError(f"Unknown signals: {unknown}")

    # -----------------------------------------------------------------
    def _f(self) -> int:
        return self.cfg.n_byzantine if self.cfg.n_byzantine > 0 else max(1, self.K // 4)

    def compute_trust(self, gradients: List[np.ndarray]) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """Return (signal_names, signal_matrix (K,S), fused_trust (K,))."""
        cfg = self.cfg
        G = _as_matrix(gradients)
        if not np.all(np.isfinite(G)):
            raise ValueError("client gradients contain NaN/inf; refusing to sanitise.")
        K = G.shape[0]
        if K != self.K:
            raise ValueError(f"engine built for K={self.K}, got {K}")
        Gl = [G[i] for i in range(K)]
        f = self._f()

        if cfg.use_corrected_reference:
            ref, _ = self_correcting_reference(Gl, f)
            align = alignment_to_reference(Gl, ref)
        else:
            align = harmony_alignment(Gl)

        available = {
            "align": lambda: align,
            "dir":   lambda: harmony_directional(Gl),
            "mag":   lambda: harmony_magnitude(Gl),
            "prox":  lambda: harmony_proximity(Gl, f),
            "cce":   lambda: harmony_coherence(Gl, f, dead=cfg.cce_dead, full=cfg.cce_full),
        }
        signals = {n: available[n]() for n in cfg.enabled_signals}
        names, M = validate_signal_matrix(signals, K)

        wmap = {"align": cfg.w_align, "dir": cfg.w_dir, "mag": cfg.w_mag,
                "prox": cfg.w_prox, "cce": cfg.w_cce}
        w = np.array([wmap[n] for n in names], dtype=np.float64)
        fused = geometric_fusion(M, weights=w, delta=cfg.delta)
        return names, M, fused

    def _trust_clip(self, G: np.ndarray, fused: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(G, axis=1)
        medn = float(np.median(norms))
        if medn < _EPS:
            return G
        Gc = G.copy()
        for i in range(len(G)):
            thr = self.cfg.clip_factor * medn * max(float(fused[i]), 0.1)
            n = float(norms[i])
            if n > thr:
                Gc[i] = G[i] * (thr / n)
        return Gc

    def aggregate(self, gradients: List[np.ndarray]) -> np.ndarray:
        """Score, gate (exclude bottom-f), clip, and aggregate. Returns (d,)."""
        cfg = self.cfg
        self._round += 1
        G = _as_matrix(gradients)
        K = G.shape[0]
        f = self._f()

        _, _, fused = self.compute_trust(gradients)

        Gc = self._trust_clip(G, fused)
        keep_idx = np.argsort(fused)[::-1][: K - f]
        kept = np.zeros(K, dtype=bool)
        kept[keep_idx] = True

        w_all = np.zeros(K, dtype=np.float64)
        wk = fused[keep_idx]
        if wk.sum() < _EPS:
            raise RuntimeError(
                "TRUST COLLAPSE: surviving clients carry zero total trust. "
                "Not recoverable by uniform fallback (that silently becomes FedAvg "
                "and hands weight to adversaries)."
            )

        if cfg.use_geometric_median:
            agg = weighted_geometric_median(Gc[keep_idx], wk)
            w_all[keep_idx] = wk / wk.sum()   # for the report only
        else:
            wk_n = wk / wk.sum()
            w_all[keep_idx] = wk_n
            agg = (wk_n[:, None] * Gc[keep_idx]).sum(axis=0)

        self.reports.append(RoundReport(
            round=self._round, signals={}, fused=fused.copy(),
            kept=kept.copy(), weights=w_all.copy(),
        ))
        return agg

    def reset(self) -> None:
        self._round = 0
        self.reports.clear()
