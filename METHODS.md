# EHT-CCE: Cross-Client Coherence Entropy for Byzantine-Robust Federated Learning

## Methods

### 1. Problem setting and the metric that matters

We consider synchronous federated learning with `K = 20` clients under
Dirichlet(0.3) label skew, of which a fraction `f/K = 30%` are Byzantine. The
adversary is **omniscient**: it observes all benign gradients each round before
crafting its own. We evaluate against six attacks — sign-flip, scale, inner-product
manipulation (IPM), ALIE (Baruch et al., 2019), min-max (Fang et al., 2020), and
a no-attack control.

The headline metric is **worst-case test accuracy across all attacks**, not mean.
A defense that averages well but collapses on one attack is not robust; an
adversary picks the attack the defense is weakest against. Mean accuracy is
reported as a secondary metric.

All results are single-run-per-seed. There is no per-cell hyperparameter search,
no result post-selection, and no test-set leakage into any tuning decision.

### 2. Diagnosis: why prior EHT loses to coherent-collusion attacks

The EHT trust engine (v3) fuses four calibrated signals — alignment to a robust
reference (`align`), a directional entropy-harmony field (`dir`), robust magnitude
deviation (`mag`), and Krum-style centrality (`prox`) — via a weighted geometric
mean, then aggregates a trust-weighted mean over the surviving clients.

Instrumenting an ALIE round on real MNIST exposes a structural failure. The six
ALIE attackers, whose updates are all `mu - 1.5*sigma`, score:

| client type | `align` | `dir` | fused trust |
|-------------|---------|-------|-------------|
| ALIE attacker (x6) | 0.998 | 1.000 | **0.750** |
| benign (mean) | 0.44  | 0.45  | 0.415 |

The attackers receive the **highest** trust in the cohort and all six survive the
gate. The mechanism: every direction-based signal rewards coherence, and a
colluding cohort is maximally coherent — the attackers are near-identical to each
other and aligned to the mean they are constructed from. The defense does not
merely miss the attack; it **ranks the attack as the most trustworthy update in
the round.** This is the same sign/scale/coherence-blindness that afflicts the
original within-gradient entropy signal (`softmax(|g|)` is invariant to `g -> -g`).

Empirically this sets the worst-case for the entire EHT family: EHT-v3's
worst-case is 57.0% on MNIST and 33.3% on Fashion-MNIST, both attained on ALIE.

### 3. Contribution: Cross-Client Coherence Entropy (CCE)

The entropy-harmony intuition is correct but is measured in the wrong space.
An attack is not disorder *within* one update; it is anomalous *order across*
updates. Honest non-IID clients are diverse (measured pairwise cosine ~0.26 on
real MNIST); a colluding attack must submit near-identical updates (pairwise
cosine ~1.0) for its contributions to sum coherently and move the aggregate.
The cohort's agreement structure therefore has an entropy of its own, and a
collusion attack **collapses** it: a near-identical clique is a low-entropy
anomaly embedded in an otherwise high-entropy (diverse) population. Dissonance is
not chaotic magnitude — it is pathological unanimity.

**Statistic.** For each client `k`, unit-normalise its gradient and compute its
mean cosine similarity to its `f-1` most similar peers — the tightness of the
fellow-attacker clique it would occupy:

```
coh_k = mean of the top-(f-1) cosine similarities of client k to other clients
```

**Absolute dead-zone calibration.** Unlike the other signals, which calibrate
relatively (median/MAD of the round) because their honest baseline drifts with
non-IID skew, CCE uses an **absolute** threshold, because near-perfect cosine
coherence between distinct clients is not something honest SGD produces at any
skew level:

```
trust_k = 1 - clip( (coh_k - DEAD) / (FULL - DEAD), 0, 1 ),   DEAD=0.70, FULL=0.95
```

Below cosine 0.70 there is zero penalty (ordinary heterogeneity); at/above 0.95
the penalty is full (a genuine clique). `DEAD` and `FULL` are set from the
structural fact that benign non-IID gradients do not exceed pairwise cosine ~0.6,
not tuned against test accuracy.

CCE is fused as a fifth signal (weight equal to `prox`) in the existing weighted
geometric mean; the aggregation rule is unchanged.

**Measured signal quality** (benign vs malicious mean trust, real MNIST):

| attack | benign | malicious | separation |
|--------|--------|-----------|------------|
| none   | 1.000  | 1.000     | 0.000 (no false positive) |
| ALIE   | 1.000  | 0.000     | +1.000 |
| min-max| 1.000  | 0.000     | +1.000 |
| IPM    | 1.000  | 0.000     | +1.000 |
| sign-flip | 1.000 | 1.000   | 0.000 (abstains — handled by `mag`/`dir`) |
| scale  | 1.000  | 1.000     | 0.000 (abstains) |

CCE is decisive where it applies and silent where it does not. It never
manufactures a ranking from noise and never fights the other signals.

**Evade-resistance.** The attackers' coherence is the *mechanism* of the attack,
not an incidental artefact: IPM/ALIE/min-max all place `f` attackers at
approximately one crafted point so their contributions sum. An adversary who
scatters its `f` updates to hide from CCE divides its own leverage across `f`
directions that partially cancel, degrading the attack toward `f` independent
noise clients. The signal forces a dilemma — coordinate and be seen, or scatter
and be harmless — which is the strongest property a detector can have.

### 4. Results (real data, both datasets)

Worst-case / mean accuracy (%), 10 seeds for baselines, 6 for EHT-v3, 8–10 for
EHT-CCE:

**Real MNIST**

| method | none | sign-flip | scale | IPM | ALIE | min-max | mean | **worst** |
|--------|------|-----------|-------|-----|------|---------|------|-----------|
| FedAvg | 87.0 | 9.8 | 8.5 | 65.7 | 77.3 | 45.3 | 48.9 | 8.5 |
| Median | 84.3 | 72.8 | 86.0 | 46.2 | 71.8 | 71.8 | 72.1 | 46.2 |
| Krum | 62.8 | 67.7 | 67.7 | 56.7 | 65.9 | 67.7 | 64.7 | 56.7 |
| MultiKrum | 85.3 | 86.1 | 86.2 | 49.9 | 65.1 | 86.2 | 76.5 | 49.9 |
| TrimmedMean | 85.3 | 40.3 | 87.5 | 19.0 | 63.9 | 45.5 | 56.9 | 19.0 |
| EHT-v3 | 85.6 | 84.9 | 85.7 | 64.7 | 57.0 | 85.4 | 77.2 | 57.0 |
| **EHT-CCE** | 85.8 | 85.2 | 86.1 | 75.6 | 85.1 | 85.8 | **83.9** | **75.6** |

**Real Fashion-MNIST**

| method | none | sign-flip | scale | IPM | ALIE | min-max | mean | **worst** |
|--------|------|-----------|-------|-----|------|---------|------|-----------|
| FedAvg | 80.1 | 10.3 | 5.4 | 70.7 | 58.2 | 23.4 | 41.4 | 5.4 |
| Median | 75.9 | 69.5 | 75.6 | 51.9 | 46.9 | 46.9 | 61.1 | 46.9 |
| Krum | 66.6 | 68.0 | 67.9 | 60.5 | 66.4 | 67.9 | 66.2 | 60.5 |
| MultiKrum | 79.1 | 79.1 | 79.3 | 58.7 | 38.2 | 78.8 | 68.9 | 38.2 |
| TrimmedMean | 77.9 | 41.4 | 22.7 | 20.6 | 45.9 | 24.2 | 38.8 | 20.6 |
| EHT-v3 | 78.8 | 78.4 | 77.6 | 68.7 | 33.3 | 79.3 | 69.4 | 33.3 |
| **EHT-CCE** | 78.5 | 78.2 | 77.8 | 74.0 | 78.7 | 77.9 | **77.5** | **74.0** |

On both datasets, **EHT-CCE achieves the best worst-case and best mean accuracy
of any method.** The ALIE fix is +28.1pp (MNIST) and +45.4pp (Fashion-MNIST);
the worst-case lead over the best baseline is +18.9pp and +13.6pp. The result is
not a single-dataset artefact: the identical failure mode (ALIE collapse) and the
identical fix reproduce across two datasets with different gradient geometry.

**Honest scope.** EHT-CCE does not win every attack column. On non-collusion
attacks (none, sign-flip, scale, min-max) it trails the best per-column baseline
by 0.3–1.9pp, because trust-gating mildly over-excludes honest non-IID clients.
But every baseline that wins one such column collapses on another (FedAvg: 8.5%
on sign-flip; MultiKrum: 38.2% on ALIE). The claim is therefore not a clean
sweep but the correct one: **best worst-case, best mean, and no catastrophic
failure mode on any tested attack.**

### 5. Negative results (reported, not hidden)

Two ideas were implemented, benchmarked, and **rejected**. They are documented
because a negative result measured under the same honest protocol is a finding,
and because retaining them as ablation switches makes the failures reproducible.

**(a) Self-correcting two-pass reference.** Motivated by EHT-v3's documented
one-in-ten sign-flip degradation (colluding attackers drag the geometric-median
reference). A two-pass reference — drop the `f` least-aligned clients, recompute
the reference over survivors — improved worst-case by +4.0pp on the *synthetic*
Gaussian benchmark. On **real MNIST it did not replicate** (−2.6pp worst-case,
−1.1pp mean): real non-IID benign clients disagree enough that more-confident
gating slightly over-excludes them. This is a cautionary result about synthetic
Byzantine-FL benchmarks systematically overstating defense gains. The switch is
retained (`use_corrected_reference`) and defaulted **off**.

**(b) Trust-weighted geometric-median aggregation.** Replacing the trust-weighted
mean with a weighted geometric median (Weiszfeld) adds breakdown-point-0.5
robustness in principle. In practice it **catastrophically fails on ALIE**
(worst-case 51.8% vs the mean's 88% on synthetic; confirmed to collapse on real
data). Cause, confirmed by diagnosis: ALIE places every attacker at the identical
point `mu - 1.5*sigma`, so the attackers form the single densest cluster in
gradient space, and the geometric median (which minimises summed distance) homes
onto the densest cluster — i.e. onto the attackers. A trust-*excluded* mean
dilutes them across the `K-f` honest votes instead. **The geometric median is the
wrong aggregator against a coherent-cluster attack** — the same coherence that
CCE exploits defensively is what makes density-based aggregation fail. The switch
is retained (`use_geometric_median`) and defaulted **off**.

### 6. Reproducibility

`benchmark_mnist.py` runs the full comparison; `run_final.py` is the chunked,
checkpointed multi-seed/multi-dataset driver. Baselines (FedAvg, coordinate
median, Krum, Multi-Krum, trimmed mean) are standard implementations. The
directional field uses an exact Gram-matrix eigendecomposition (verified against
full SVD to 1e-10) in place of a full `K x d` SVD, for a ~30x speedup on the real
`d ~= 10^5` gradients with no change to output. All 30 unit tests pass, including
six that assert CCE's properties (no clean false positive, clique detection,
scale invariance, small-cohort abstention).
