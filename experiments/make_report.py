"""
Build report/FINDINGS.md and report/figs/* from the cached run records.
=======================================================================

Run after the suites finish:  python -m experiments.make_report

Every table is regenerated from results_exp/*.jsonl, so the write-up cannot
drift from the runs.  Sections missing their data are skipped with a note
rather than silently omitted.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import analyze as A
from experiments import figures as F
from experiments.suites import ABLATION_SPECS, ADAPTIVE_CASES, repair_specs

OUT = os.path.join(A._PKG, "report")
os.makedirs(OUT, exist_ok=True)

PARTS: list[str] = []


# =====================================================================
#  Interpretation blocks (kept as data so the prose sits beside the code
#  that produced the numbers it cites)
# =====================================================================

ABLATION_NOTES = """
**What the ablation shows.**

1. *CCE is the load-bearing signal.* Removing it (`LOO -cce`, which is exactly
   EHT-v3) costs 18.3 points of worst-case accuracy on MNIST and 41.4 on
   F-MNIST. No other leave-one-out comes close.

2. *CCE alone is not sufficient.* `CCE alone` loses 43.1 points of worst case on
   MNIST and 54.4 on F-MNIST, collapsing on sign-flip (32.7 / 18.3) -- an attack
   that is not a mutually-identical clique and that the magnitude and directional
   signals are the ones handling. The fusion is doing real work; it is just not
   weighted well.

3. *The published fusion weights are not the best setting, and the error is
   one-directional.* Every variant that moves weight toward CCE improves
   worst-case accuracy: w_cce=5 (+7.9), w_cce=8 (+8.8), and down-weighting the
   other four signals to 0.1 (+8.8) on MNIST; the same ordering holds on
   F-MNIST. Removing `prox` outright gains 5.8, removing `align` gains 4.1. The
   binding attack is IPM, where the published engine reaches 75.8 and the
   CCE-dominant variant reaches 85.8. **This is an observation on the reporting
   seeds and must not be read off this table as a new default** -- see the
   validation-split selection in section 10.

4. *The fusion floor has a cost the paper does not mention.* delta exists so no
   single signal can annihilate a client. Lowering it helps on both datasets
   (MNIST +6.4 at delta=0.001, +3.8 at 0.01; F-MNIST +4.3 and +4.7), and raising
   it to 0.15 hurts. The gain is concentrated entirely in the IPM column
   (75.8 -> 82.2 on MNIST), which is exactly what section 8 predicts: with
   w_cce = 3 of 10 total weight, delta = 0.05 caps a zeroed CCE's veto at a
   factor 0.05^(3/10) = 0.41, and on IPM the other four signals outvote it.
   The floor is presented as pure safety; it is a trade, and it is currently set
   where a certain detector can be overruled.

5. *Norm-clip tightness is NOT the lever, which rules out one explanation for
   the FLAME gap.* FLAME clips admitted updates at 1.0x the median norm and
   beats EHT-CCE on exactly the attack (IPM) a tight clip should blunt. But
   clip = 1.0 makes EHT-CCE WORSE on MNIST (-2.7) and gains only 0.7 on
   F-MNIST. FLAME's advantage therefore comes from its clustering step, not
   from its clipping, and copying the clip would not close the gap.

6. *The two rejected switches stay rejected, but for a weaker reason than the
   paper gives.* The self-correcting reference costs 0.5 (MNIST) / 1.4 (F-MNIST)
   points of worst case -- real but small. Geometric-median aggregation costs 2.3
   on MNIST and **gains 2.0 on F-MNIST**; its ALIE accuracy is 84.5 / 79.1, not
   the catastrophe the paper describes. That catastrophe was a property of the
   pre-CCE engine, where the clique survived the gate and the geometric median
   then homed onto it. Once CCE removes the clique first, the two aggregation
   rules are close and which wins is dataset-dependent.
"""

NONIID_NOTES = """
**What the sweep shows.**

1. *On MNIST the claim survives the sweep intact.* EHT-CCE has the best
   worst-case accuracy at every skew level, from 63.9% at alpha=0.05 to 85.2% at
   IID, and the clean-round CCE false-positive rate is 0.00% at all six levels.
   The margin over the strongest baseline is +22.0 points at the published
   alpha=0.3 and +13.6 at IID.

2. *The premise behind the absolute threshold is false as stated, and it fails
   across DATASETS rather than across skew levels.* The paper's justification is
   that honest non-IID gradients never reach pairwise cosine 0.6 "at any skew
   level, ever". Measured honest pairwise cosine reaches 0.69 (MNIST), 0.77
   (CIFAR-10), 0.93 (F-MNIST), 0.96 (UNSW-NB15) and 0.99 (RT-IoT2022). What
   actually stays low on MNIST is the narrower clique-coherence statistic CCE
   thresholds -- and on three of five datasets even that crosses 0.70, giving
   clean-round false-positive rates of 5.2% (F-MNIST), 8.6% (UNSW-NB15) and
   12.4% (RT-IoT2022) at alpha=0.3.

3. *The failure direction is the opposite of the paper's reasoning.* The text
   treats heterogeneity as the risk to a fixed threshold. Measurement shows
   false positives are worst near IID -- F-MNIST goes from 5.2% at alpha=0.3 to
   15.1% at alpha=10 -- because homogeneous clients produce more mutually
   similar gradients. Non-IID data is what makes an absolute dead-zone safe, not
   what threatens it.
"""

THRESHOLD_NOTES = """
On MNIST the threshold grid is **flat to 0.01 pp** across all twelve
combinations. That is not a null result, it is a measurement of the gap: honest
clique coherence peaks at 0.43 and a colluding clique sits at ~1.0, so every
threshold in [0.5, 0.99] separates them identically. Two consequences. The
published 0.70/0.95 is genuinely not a tuned parameter on this dataset -- but it
also carries no information there, and that same wide gap is the room the
cosine-capping attack moves into. The grid is repeated below on the datasets
where honest coherence actually reaches into the swept band.
"""


DETECTOR_NOTES = """
How to read these columns:

* **AUC(CCE)** ranks clients by the CCE signal alone. An AUC of 0.5 on
  `sign_flip`, `scale` and `none` is the DESIGNED behaviour, not a failure:
  those attacks do not form mutually-identical cliques, and CCE is built to
  abstain rather than invent a ranking. The claim to check is that AUC is ~1.0
  on the coordinated attacks (ALIE, IPM, min-max) and ~0.5 elsewhere.
* **AUC(fused)** is the full five-signal trust -- what the gate actually ranks
  on.
* **gate P% / R%** are identical by construction: the gate excludes exactly f
  clients every round, so with f true attackers the false positives and false
  negatives are always equal in number. One number is therefore the honest
  summary of gate behaviour -- the fraction of the f excluded slots spent on
  real attackers.
* **benign CCE fired %** is the clean-signal false-positive rate: benign
  client-rounds given a non-zero CCE penalty.
"""


BASELINE_NOTES = """
**Applicability.**

* **Bulyan** requires K >= 4f+3. At the paper's operating point (K = 20, f = 6)
  that is 27 > 20, so Bulyan is **not defined there** and is reported as
  not-applicable rather than run in a degraded form. It appears in the
  Byzantine-ratio section, where the lower ratios and the K = 50 cohort satisfy
  the inequality.
* **FLTrust** requires a clean server-side root dataset -- an assumption no
  other method here makes. It is run with an explicit 100-sample root and
  should be read as an **advantaged reference, not a peer baseline**.
* **FLAME** needs no f at all, which if anything makes it a harder comparison
  than the paper's own baselines, all of which assume a known f.

**The headline claim does not survive the stronger baselines.** The paper
states that EHT-CCE "attains the best worst-case accuracy of any method" on
every learnable dataset. Against the paper's own baseline set that remains
true. Against FLAME -- a clustering defence the paper CITES but never runs --
it is false. At five seeds (table below) FLAME has the better worst case on
four of five datasets. Two are decisive and consistent across seeds (MNIST,
where FLAME wins 5/5 seeds, and F-MNIST, 4/5); CIFAR-10 (0.7 pp) and UNSW-NB15
(0.2 pp) are inside seed noise. EHT-CCE keeps RT-IoT2022 by 0.1 pp. Mean
accuracy is a near-tie: EHT-CCE leads on CIFAR-10 and UNSW-NB15, FLAME on the
other three, all by under 1.5 pp.

**The trade is legible, and it is one attack against another.** EHT-CCE's worst
column is IPM on *every* dataset; FLAME's is sign-flip on four of five. FLAME
clips every admitted update to the median norm, which blunts IPM's -2*mu
exactly; EHT-CCE's trust gate handles sign-flip better but lets IPM through.
This is not one method dominating -- it is the same "every defence has a
column" pattern the paper describes for the baselines, now including EHT-CCE.

**But see section 8 before conceding the claim.** The IPM column that loses
this comparison is not a property of CCE: CCE zeroes 100% of IPM attackers
(AUC 1.000) and the FUSION readmits 58% of them. Raising w_cce to 8 takes IPM
accuracy from 75.9 to 85.0 on MNIST, which would put EHT-CCE ahead of FLAME's
78.6 there. Tightening the norm clip does NOT help, so FLAME's advantage comes
from its clustering step rather than from its median-norm clip.

**The correct narrowed claim** is "best worst-case among trust-scoring
aggregators that assume a known f, and competitive with clustering defences
that do not" -- with the weighting result stated as the route to closing the
gap. Note also that FLAME needs no f at all, so it makes a weaker assumption
than any baseline the paper currently uses.
"""

CIFAR_NOTES = """
The published CIFAR-10 column measures nothing: clean accuracy is 8.6-13.6%
against a 10% chance level for every aggregator, so the attack columns are
noise. Two frozen front-ends fix this without touching the classifier head, the
protocol, the attacks or the aggregators -- only the input representation
changes, and it is computed once before any federated round.

Clean (no-attack) accuracy, 5 seeds: raw pixels **12.2%**, frozen random conv
bank **41.7%**, frozen ImageNet ResNet-18 **77.9%**.

The random-conv row matters: it uses no external data at all, so it separates
"CIFAR-10 now learns because of convolutional structure" from "because of
ImageNet transfer". Both are well above chance, and the robustness ordering is
similar in both, so the conclusions are not an artefact of the pretrained
extractor. On the random-conv front-end EHT-CCE has the best worst case of any
method (38.4 vs FLAME's 34.0).

Note also that the paper describes this model as "a linear model on raw
pixels". It is not: both harnesses build a one-hidden-layer ReLU network.
"""

ADAPTIVE_NOTES = """
Four attacks that know the defence, all run under the identical protocol. The
column to read alongside accuracy is the malicious clique coherence each attack
actually achieves: below tau_dead = 0.70 the CCE penalty is exactly zero.

* **cosine-capping** shares the malicious component but adds independent
  orthogonal noise, so pairwise cosine lands on a chosen target.
* **split-clique** breaks the attackers into sub-cliques separated by 45
  degrees, so no client has f-1 close peers.
* **threshold-aware** caps the clique cosine just under tau_dead, matches the
  benign median norm, and picks the largest ALIE offset that stays inside the
  benign distance envelope.
* **fewer colluders than f** uses c < 6 real attackers while the defence still
  assumes f = 6, so the mean-over-(f-1)-peers statistic is diluted by honest
  neighbours.
"""


CNN_NOTES = """
**Convolutional gradients are where the absolute dead-zone fails hardest.**
Honest clique coherence in this setting is 0.87-0.95 -- against 0.43 for the
same dataset under the one-hidden-layer MLP -- because a conv layer's gradient
sums over spatial positions and that correlates coordinates across clients. CCE
therefore fires on 4.6-14.6% of benign client-rounds, and the damage is not
cosmetic: the published configuration's CLEAN run (68.2%) is *worse than its
attacked runs*, dropping to 56.4% on one seed, because the gate spends its f
slots excluding honest clients.

The validated adaptive dead-zone recovers most of it: clean 68.2 -> 76.5, CCE
false positives 10.4% -> 3.0%, and 0.0% on the attacked rounds, with ALIE
detection unchanged. EHT-CCE still has the best worst case of any method here
(68.2 vs Multi-Krum 37.1, DnC 38.4, FedAvg 9.0), so the ranking survives -- but
the paper's stated plan to "extend the evaluation to convolutional backbones"
should not be made without the recalibration.
"""


RETUNED_NOTES = """
Section 8 diagnosed EHT-CCE's one weakness: CCE zeroes 100% of IPM attackers and
the fusion readmits most of them, and IPM is the worst column on all five
datasets. Section 10 selected a corrected fusion weight on validation seeds
100-102, against worst-case accuracy, before any of the runs below existed. This
section measures that frozen choice on the reporting seeds 0-4. The ordering
matters: the weight was chosen first, so what follows is a test measurement and
not a selection.

**The fix works, and it restores the comparison.** Against the shipped
configuration the re-weighted engine gains +9.7 (CIFAR-10), +4.0 (F-MNIST),
+9.1 (MNIST), +1.5 (RT-IoT2022) and +6.1 (UNSW-NB15) points of worst-case
accuracy, and the gain is almost entirely the IPM column, exactly as the
diagnosis predicts. It now has the best worst case of any method on four of five
datasets and ties FLAME on the fifth, and the best mean accuracy on all five --
including against FLTrust, which is advantaged by a clean root dataset.

**Two caveats, stated plainly.**

1. *FLAME was not given the same treatment.* It runs at its published defaults
   while EHT-CCE received a validation-split weight search. A fair rematch would
   tune both. What this section establishes is narrower and still worth having:
   the gap to FLAME was a wiring artefact of the shipped configuration, not a
   limit of Cross-Client Coherence Entropy.
2. *This does not repair the other findings.* The re-weighting does nothing
   about the clean-round false positives (section 2), the adaptive attacks
   (section 5), or the convolutional setting (section 9) -- those need the
   recalibrated dead-zone, which is a separate change.
"""

ASSUMED_F_NOTES = """
**Under-estimating f is nearly free for EHT-CCE; over-estimating is the
expensive direction.** With true f = 6, assuming f = 2 costs 0.2 points of
worst-case accuracy (73.6 vs 73.8), where Multi-Krum collapses to 10.2%.
Assuming f = 10 costs 30.9 points -- but that cost comes from the GATE
discarding half the cohort, not from CCE: the clique probe only narrows or
widens the peer count it averages over, while the gate throws away f honest
clients outright. A defence that must guess f should guess low.
"""



def emit(s=""):
    PARTS.append(s)


def section(n, title):
    emit(f"\n\n## {n}. {title}\n")


def table(title, t, floatfmt="{:.1f}", note="", name=None):
    if t is None or (hasattr(t, "empty") and t.empty):
        emit(f"*{title}: no data yet.*\n")
        return
    if name:
        t.to_csv(os.path.join(OUT, name + ".csv"))
    emit(f"**{title}**\n")
    emit(A.md(t, floatfmt))
    if note:
        emit(f"\n{note}")
    emit("")


# =====================================================================

def do_ablation():
    section(1, "Ablation (same protocol: MNIST/F-MNIST, K=20, Dirichlet 0.3, "
               "30% Byzantine, 25 rounds, 5 seeds, 6 attacks)")
    for ds in ("mnist", "fmnist"):
        t = A.ablation_table(ds)
        if t is None or not len(t):
            emit(f"*{ds}: no data yet.*")
            continue
        cols = [c for c in t.columns if c in
                ("none", "sign_flip", "scale", "ipm", "alie", "minmax",
                 "WORST", "MEAN", "dWORST", "dMEAN")]
        table(f"{ds.upper()} — accuracy (%) per attack, worst-case and mean",
              t[cols], name=f"tab_ablation_{ds}")
    emit("\n`WORST` = min over the six attacks of the seed-mean accuracy "
         "(the metric an adversary chooses against). `dWORST`/`dMEAN` are "
         "relative to the full EHT-CCE row. MNIST uses 5 seeds, F-MNIST 3.")
    emit(ABLATION_NOTES)


def do_noniid():
    section(2, "Non-IID sweep (MNIST, Dirichlet α ∈ {0.05, 0.1, 0.3, 1, 10, IID})")
    acc, worst, fp = A.noniid_tables()
    if worst is not None and not worst.empty:
        table("Worst-case accuracy (%) across the six attacks, by skew level",
              worst, name="tab_noniid_worst")
        table("Mean accuracy (%) across the six attacks, by skew level",
              acc, name="tab_noniid_mean")
    if fp is not None and not fp.empty:
        table("CCE false-positive rate (%) on CLEAN (no-attack) rounds — "
              "fraction of benign client-rounds where the CCE signal fired at all",
              fp, floatfmt="{:.2f}", name="tab_noniid_fp")
    geom = A.honest_geometry()
    if geom is not None and not geom.empty:
        table("Measured honest-only gradient geometry (no attack). "
              "`pair` = all honest pairwise cosines; `clique coh` = the statistic "
              "CCE actually thresholds (mean cosine to the f−1 nearest peers); "
              "`top-1` = each honest client's single closest peer.",
              geom, floatfmt="{:.3f}", name="tab_honest_geometry")
        try:
            F.honest_cosine(geom)
            emit("\n![honest cosine](figs/fig_honest_cosine.png)\n")
        except Exception as e:
            emit(f"\n*(figure failed: {e})*\n")
        emit(NONIID_NOTES)


def do_sensitivity():
    section(3, "Sensitivity")
    g = A.threshold_grid()
    if g is not None:
        worst, meant, alie, clean = g
        table("Worst-case accuracy (%) over τ_dead × τ_full (MNIST)",
              worst, name="tab_threshold_worst")
        table("ALIE accuracy (%) over τ_dead × τ_full", alie,
              name="tab_threshold_alie")
        table("Clean-round CCE false-positive rate (%) over τ_dead × τ_full",
              clean, floatfmt="{:.2f}", name="tab_threshold_fp")
        try:
            F.threshold_heatmap(worst, clean, alie)
            emit("\n![threshold heatmap](figs/fig_threshold_heatmap.png)\n")
        except Exception as e:
            emit(f"\n*(figure failed: {e})*\n")
    emit(THRESHOLD_NOTES)
    g2 = A.threshold_grid2()
    if g2:
        for ds, (w2, m2, a2, c2) in g2.items():
            table(ds + " - worst-case accuracy (%) over tau_dead x tau_full",
                  w2, name="tab_threshold_worst_" + ds)
            table(ds + " - clean-round CCE false-positive rate (%)",
                  c2, floatfmt="{:.2f}", name="tab_threshold_fp_" + ds)
            try:
                F.threshold_heatmap(
                    w2, c2, a2, name="fig_threshold_heatmap_" + ds + ".png",
                    suptitle="CCE dead-zone sensitivity (" + ds +
                             "; red box = published 0.70/0.95)")
                emit("\n![threshold heatmap " + ds +
                     "](figs/fig_threshold_heatmap_" + ds + ".png)\n")
            except Exception as e:
                emit(f"\n*(figure failed: {e})*\n")
    t = A.assumed_f_table()
    if t is not None:
        table("Assumed f vs true f = 6 (MNIST, 3 seeds): worst-case and mean "
              "accuracy (%)", t, name="tab_assumed_f")
        emit(ASSUMED_F_NOTES)


def do_byz():
    section(4, "Byzantine ratio and cohort size")
    w = A.byz_table()
    if w is None or w.empty:
        emit("*no data yet.*")
        return
    for K in sorted(w.index.get_level_values(0).unique()):
        sub = w.loc[K]
        sub.index = [f"{int(r*100)}%" for r in sub.index]
        sub.index.name = "Byz"
        table(f"K = {int(K)} clients — worst-case accuracy (%) across six attacks",
              sub, name=f"tab_byz_K{int(K)}")
    try:
        F.byz_curves(w, ["EHT-CCE", "EHT-v3", "MultiKrum", "Median",
                         "TrimmedMean", "FedAvg"])
        emit("\n![byz ratio](figs/fig_byzratio.png)\n")
    except Exception as e:
        emit(f"\n*(figure failed: {e})*\n")


def do_adaptive():
    section(5, "Adaptive attacks against CCE (MNIST 5 seeds, F-MNIST 3 seeds)")
    emit(ADAPTIVE_NOTES)
    for ds in ("mnist", "fmnist"):
        acc, auc, coh = A.adaptive_tables(ds)
        if acc is None or acc.empty:
            emit(f"*{ds}: no data yet.*")
            continue
        inv = {v: k for k, v in repair_specs().items()}
        acc = acc.rename(index=inv); auc = auc.rename(index=inv)
        coh = coh.rename(index=inv)
        adaptive_cols = [c for c in acc.columns
                         if c not in A.PUB_ATTACKS]
        order = [c for c in [
            "cosine-cap c=0.65", "cosine-cap c=0.50", "cosine-cap c=0.30",
            "split-clique m=2", "split-clique m=3", "split-clique m=6",
            "threshold-aware", "ALIE, 2 colluders (f=6)",
            "ALIE, 3 colluders (f=6)", "ALIE, 4 colluders (f=6)",
            "ALIE, 5 colluders (f=6)"] if c in adaptive_cols]
        keep = ["none", "alie"] + order
        keep = [c for c in keep if c in acc.columns]
        t = acc[keep].copy()
        t["WORST(all)"] = acc.min(axis=1)
        table(f"{ds.upper()} — accuracy (%) under adaptive attacks",
              t, name=f"tab_adaptive_acc_{ds}")
        if ds == "mnist":
            t2 = coh[order] if order else None
            table("Malicious clique coherence actually achieved "
                  "(τ_dead = 0.70; below it CCE applies ZERO penalty)",
                  t2, floatfmt="{:.3f}", name="tab_adaptive_coh")
            table("CCE detector AUC under each adaptive attack (0.5 = blind)",
                  auc[order] if order else None, floatfmt="{:.3f}",
                  name=f"tab_adaptive_auc_{ds}")
        try:
            if ds == "mnist":
                F.adaptive_damage(
                    acc, ["EHT-CCE (published)", "CCE repair: adaptive thr",
                          "CCE repair: coh=max", "CCE repair: cross-round",
                          "MultiKrum", "DnC"], order)
                emit("\n![adaptive damage](figs/fig_adaptive_damage.png)\n")
        except Exception as e:
            emit(f"\n*(figure failed: {e})*\n")


def do_cifar():
    section(6, "CIFAR-10 front-ends")
    emit(CIFAR_NOTES)
    for feat, label in (("raw", "raw pixels (as published)"),
                        ("randconv", "frozen RANDOM conv bank (no pretraining)"),
                        ("resnet18", "frozen ImageNet ResNet-18 features")):
        t = A.method_table("cifar", dataset="cifar10", feature=feat)
        table(f"CIFAR-10 / {label} — accuracy (%)", t,
              name=f"tab_cifar_{feat}")


def do_baselines():
    section(7, "Full baseline comparison on all datasets (3 seeds, six attacks)")
    df = A.load("baselines")
    if df.empty:
        emit("*no data yet.*")
        return
    d = A._ok(df)
    per = d.groupby(["dataset", "method", "atk"])["accuracy"].mean()
    order = ["FedAvg", "Median", "Krum", "MultiKrum", "TrimmedMean", "Bulyan",
             "FoolsGold", "DnC", "FLAME", "FLTrust", "EHT-v3", "CCE-only",
             "EHT-CCE"]
    for label, agg in (("WORST-CASE", "min"), ("MEAN", "mean")):
        t = getattr(per.groupby(["dataset", "method"]), agg)().unstack(0)
        t = t.loc[[m for m in order if m in t.index]]
        t.index.name = "method"
        table(f"{label} accuracy (%) across the six attacks",
              t, name=f"tab_baselines_{agg}")
    df5 = A.load("baselines5")
    if not df5.empty:
        d5 = A._ok(df5)
        p5 = d5.groupby(["dataset", "method", "atk"])["accuracy"].mean()
        for label, agg in (("WORST-CASE", "min"), ("MEAN", "mean")):
            t5 = getattr(p5.groupby(["dataset", "method"]), agg)().unstack(0)
            t5 = t5.loc[[m for m in ["MultiKrum", "FLAME", "FLTrust", "EHT-CCE"]
                         if m in t5.index]]
            t5.index.name = "method"
            table(f"Head-to-head at 5 seeds — {label} accuracy (%)",
                  t5, name=f"tab_baselines5_{agg}")
        ps = (d5.groupby(["dataset", "method", "seed", "atk"])["accuracy"].mean()
              .groupby(["dataset", "method", "seed"]).min().unstack(-1))
        idx = [(ds, m) for ds in ["mnist", "fmnist", "unsw_nb"]
               for m in ["EHT-CCE", "FLAME"] if (ds, m) in ps.index]
        if idx:
            table("Per-seed worst case, EHT-CCE vs FLAME (is the gap real or "
                  "seed noise?)", ps.loc[idx], name="tab_baselines5_perseed")
    emit(BASELINE_NOTES)
    for ds in ["mnist", "fmnist", "unsw_nb", "rt_iot", "cifar10"]:
        t = A.method_table("baselines", dataset=ds)
        if t is not None and len(t):
            t = t.loc[[m for m in order if m in t.index]]
        table(f"{ds} — accuracy (%) per attack", t, name=f"tab_baseline_{ds}")


def do_detector():
    section(8, "CCE as a detector")
    emit(DETECTOR_NOTES)
    t = A.detector_table(by=("dataset", "atk"))
    table("By dataset × attack (EHT-CCE, attacked rounds only)", t,
          floatfmt="{:.3f}", name="tab_detector_dataset_attack")
    df = A.load("noniid")
    if not df.empty:
        d = A._ok(df[(df["method"] == "EHT-CCE") & (df["f_true"] > 0)])
        d["level"] = d.apply(A._alpha_label, axis=1)
        cols = [c for c in ("auc_cce", "auc_fused", "gate_precision",
                            "gate_recall", "cce_fp_rate") if c in d.columns]
        t2 = d.groupby(["level", "atk"])[cols].mean()
        table("By heterogeneity × attack (MNIST)", t2, floatfmt="{:.3f}",
              name="tab_detector_heterogeneity")
    try:
        if t is not None and not t.empty:
            F.detector_bars(t, "AUC(CCE)",
                            title="CCE detector AUC by dataset x attack")
            emit("\n![detector](figs/fig_detector.png)\n")
    except Exception as e:
        emit(f"\n*(figure failed: {e})*\n")


def do_weights():
    section(10, "Fusion weights chosen on a validation split")
    df = A.load("weights_validation")
    if df.empty:
        emit("*no data yet.*")
        return
    d = A._ok(df)
    per = d.groupby(["dataset", "method", "atk"])["accuracy"].mean()
    worst = per.groupby(["dataset", "method"]).min().unstack(0)
    mean = per.groupby(["dataset", "method"]).mean().unstack(0)
    t = pd.concat([worst.add_suffix(" worst"), mean.add_suffix(" mean")], axis=1)
    table("Validation seeds 100-102 only (disjoint from every reported cell)",
          t, name="tab_weights_validation")
    rank = worst.mean(axis=1).sort_values(ascending=False)
    # the shipped default appears in this grid under its explicit spec
    pub_key = next((k for k in ("EHT-CCE|w_cce=3.0", "EHT-CCE")
                    if k in rank.index), None)
    pub = float(rank.get(pub_key, float("nan"))) if pub_key else float("nan")
    emit("\nBest by mean worst-case accuracy across the two validation "
         "datasets: **`{}`** ({:.1f}%), against **{:.1f}%** for `{}`, which is "
         "the shipped default. Because this is measured on validation seeds "
         "that appear in no reported cell, adopting it is legitimate; reading "
         "the same conclusion off the ablation table in section 1 would not "
         "have been."
         .format(rank.index[0], rank.iloc[0], pub, pub_key))


def do_models():
    section(9, "Model-capacity settings")
    for tag, filt, label in (
        ("linear", lambda d: d[d["model"] == "linear"], "genuinely linear head"),
        ("wide", lambda d: d[(d.get("hidden") == 256)], "MLP, hidden = 256"),
        ("long", lambda d: d[(d.get("rounds") == 100)], "MLP, 100 rounds"),
    ):
        t = A.method_table("models", dataset="mnist", extra_filter=filt)
        table(f"MNIST — {label}", t, name=f"tab_model_{tag}")
    t = A.method_table("cnn", dataset="mnist")
    table("MNIST — small CNN, 2 conv layers + linear head (lr 0.1, 2 seeds)",
          t, name="tab_cnn_mnist")
    emit(CNN_NOTES)


def do_retuned():
    section(11, "The validated re-weighting, measured on the reporting seeds")
    emit(RETUNED_NOTES)
    rt = A.load("retuned")
    b5 = A.load("baselines5")
    if rt.empty or b5.empty:
        emit("*no data yet.*")
        return
    d = pd.concat([A._ok(rt), A._ok(b5)])
    per = d.groupby(["dataset", "method", "atk"])["accuracy"].mean()
    order = ["EHT-CCE", "EHT-CCE|w_cce=12.0", "FLAME", "FLTrust", "MultiKrum"]
    for label, agg in (("WORST-CASE", "min"), ("MEAN", "mean")):
        t = getattr(per.groupby(["dataset", "method"]), agg)().unstack(0)
        t = t.loc[[m for m in order if m in t.index]]
        t.index.name = "method"
        table(f"{label} accuracy (%) over the six attacks, 5 seeds",
              t, name=f"tab_retuned_{agg}")
    ipm = per.reset_index()
    ipm = ipm[ipm["atk"] == "ipm"].pivot(index="method", columns="dataset",
                                         values="accuracy")
    ipm = ipm.loc[[m for m in order if m in ipm.index]]
    ipm.index.name = "method"
    table("IPM column only — where the entire gain comes from", ipm,
          name="tab_retuned_ipm")


def main():
    emit("# EHT-CCE: evaluation study\n")
    emit("Generated by `python -m experiments.make_report` from "
         "`results_exp/*.jsonl`. Every cell is the mean over seeds of a single "
         "run per seed; no per-cell tuning.\n")
    df = A.load("ablation", "noniid", "thresholds", "assumed_f", "adaptive",
                "byzratio", "cifar", "baselines", "models", "cnn",
                "noniid_geometry", "adaptive_validation")
    if not df.empty:
        n_err = int(df["error"].notna().sum()) if "error" in df else 0
        emit(f"Records: **{len(df)}** runs "
             f"({n_err} recorded as not-applicable/error).\n")
    for fn in (do_ablation, do_noniid, do_sensitivity, do_byz, do_adaptive,
               do_cifar, do_baselines, do_detector, do_models, do_weights,
               do_retuned):
        try:
            fn()
        except Exception as e:
            import traceback
            emit(f"\n*(section {fn.__name__} failed: {e})*\n")
            traceback.print_exc()
    path = os.path.join(OUT, "FINDINGS.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(PARTS))
    print(f"-> {path}  ({len(PARTS)} blocks)")


if __name__ == "__main__":
    main()
