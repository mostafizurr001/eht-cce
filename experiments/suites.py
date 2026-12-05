"""
Job definitions for every experiment in the study.
==================================================

Each suite returns a list of job dicts (Protocol fields + "method").  Running a
suite is `python -m experiments.run_suite <name>`.  Results accumulate in
results_exp/<name>.jsonl keyed by content, so suites are re-runnable and
extendable without recomputing anything.

SEED DISCIPLINE
---------------
  seeds 0-4     REPORTING seeds.  Every number in the write-up comes from these.
  seeds 100-102 VALIDATION seeds.  Used only to choose the hyper-parameters of
                the proposed CCE repairs, and only against clean-round
                false-positive rate and detector AUC -- never against test
                accuracy.  No reported number is produced on these seeds.

HOW MANY SEEDS, AND WHY IT VARIES
---------------------------------
Measured throughput on the machine this study ran on is ~4.1 s per federated
run and does not improve past two worker processes (1 worker 6.4 s/job, 4
workers 4.1 s/job, 7 workers 4.3 s/job -- the workload is memory-bandwidth
bound on a 16 MB cohort matrix, not core bound).  The seed budget is therefore
spent where variance actually threatens a conclusion:

  5 seeds  the non-IID sweep (the claim most at risk), the MNIST ablation, the
           MNIST adaptive-attack table, and the threshold grid;
  3 seeds  everything else -- second-dataset confirmations, the baseline grid,
           the Byzantine-ratio grid, model-capacity checks;
  2 seeds  the CNN setting (a single run there costs ~35 s).

Every table states its seed count.  Nothing is reported as a single run.
"""
from __future__ import annotations

from typing import Dict, List

SEEDS = [0, 1, 2, 3, 4]
SEEDS3 = [0, 1, 2]
SEEDS2 = [0, 1]
VAL_SEEDS = [100, 101, 102]

PUB_ATTACKS = ["none", "sign_flip", "scale", "ipm", "alie", "minmax"]
PUB_METHODS = ["FedAvg", "Median", "Krum", "MultiKrum", "TrimmedMean",
               "EHT-v3", "EHT-CCE"]
NEW_BASELINES = ["FoolsGold", "Bulyan", "DnC", "FLAME", "FLTrust"]
ALL_DATASETS = ["mnist", "fmnist", "unsw_nb", "rt_iot", "cifar10"]


def _jobs(methods, attacks, seeds, **base) -> List[dict]:
    out = []
    for m in methods:
        for a in attacks:
            for s in seeds:
                j = dict(base)
                j["method"] = m
                if isinstance(a, tuple):
                    j["attack"], j["attack_params"] = a[0], a[1]
                else:
                    j["attack"] = a
                j["seed"] = s
                out.append(j)
    return out


# =====================================================================
#  E1  Ablation
# =====================================================================

ABLATION_SPECS: Dict[str, str] = {
    # --- the two end points ---
    "EHT-v3 (no CCE)":            "EHT-CCE|signals=align,dir,mag,prox",
    "CCE alone":                  "CCE-only",
    "EHT-CCE (full)":             "EHT-CCE",
    # --- leave-one-out over the five signals ---
    "LOO -align":                 "EHT-CCE|signals=dir,mag,prox,cce",
    "LOO -dir":                   "EHT-CCE|signals=align,mag,prox,cce",
    "LOO -mag":                   "EHT-CCE|signals=align,dir,prox,cce",
    "LOO -prox":                  "EHT-CCE|signals=align,dir,mag,cce",
    "LOO -cce":                   "EHT-CCE|signals=align,dir,mag,prox",
    # --- fusion weights on CCE (default w_cce=3) ---
    "w_cce=0.5":                  "EHT-CCE|w_cce=0.5",
    "w_cce=1":                    "EHT-CCE|w_cce=1.0",
    "w_cce=2":                    "EHT-CCE|w_cce=2.0",
    "w_cce=5":                    "EHT-CCE|w_cce=5.0",
    "w_cce=8":                    "EHT-CCE|w_cce=8.0",
    "uniform weights":            "EHT-CCE|w_align=1.0|w_dir=1.0|w_mag=1.0|w_prox=1.0|w_cce=1.0",
    "prox-heavy (w_prox=6)":      "EHT-CCE|w_prox=6.0",
    "CCE-dominant (others=0.1)":  "EHT-CCE|w_align=0.1|w_dir=0.1|w_mag=0.1|w_prox=0.1|w_cce=3.0",
    # --- fusion domain floor (default delta=0.05) ---
    # The floor is what stops any one signal annihilating a client.  It also
    # CAPS how hard a zeroed CCE can veto: with w_cce=3 of 10 total weight the
    # most a CCE of 0 can multiply a client's fused trust by is
    # 0.05^(3/10) = 0.41.  Measured on IPM, CCE zeroes 100% of attackers
    # (AUC 1.000) and the gate still admits 58% of them -- the other four
    # signals outvote a certain detector.  These rows test whether the floor is
    # the mechanism.
    "delta=0.001":                "EHT-CCE|delta=0.001",
    "delta=0.01":                 "EHT-CCE|delta=0.01",
    "delta=0.15":                 "EHT-CCE|delta=0.15",
    # --- norm-clip tightness (default 2.0 x median x trust) ---
    # FLAME beats EHT-CCE on exactly the attack (IPM) that a tighter norm clip
    # blunts, and FLAME clips at 1.0 x median.  So the clip factor is a
    # candidate explanation for the gap and belongs in the ablation.
    "clip=1.0":                   "EHT-CCE|clip_factor=1.0",
    "clip=1.5":                   "EHT-CCE|clip_factor=1.5",
    "clip=3.0":                   "EHT-CCE|clip_factor=3.0",
    # --- the two rejected switches, as extra rows ---
    "+ self-correcting reference": "EHT-CCE-corrected",
    "+ geometric-median aggregation": "EHT-CCE-geom",
}


def ablation():
    jobs = []
    for spec in ABLATION_SPECS.values():
        jobs += _jobs([spec], PUB_ATTACKS, SEEDS, dataset="mnist")
    for spec in ABLATION_SPECS.values():
        jobs += _jobs([spec], PUB_ATTACKS, SEEDS3, dataset="fmnist")
    return jobs


# =====================================================================
#  E2  Non-IID levels  (the claim most at risk -> 5 seeds)
# =====================================================================

ALPHA_LEVELS = [(0.05, False), (0.1, False), (0.3, False), (1.0, False),
                (10.0, False), (1.0, True)]     # last = IID


def noniid():
    methods = ["EHT-CCE", "EHT-v3", "CCE-only", "FedAvg", "Median",
               "MultiKrum", "FoolsGold", "DnC"]
    jobs = []
    for a, iid in ALPHA_LEVELS:
        jobs += _jobs(methods, PUB_ATTACKS, SEEDS,
                      dataset="mnist", alpha=a, iid=iid)
    return jobs


def noniid_geometry():
    """Honest-gradient geometry across every dataset and skew level.

    Clean rounds only: the honest pairwise cosine distribution is a property of
    the COHORT, not of any defence, and these runs exist only to record it and
    the clean-round false-positive rate that follows from it.
    """
    jobs = []
    for ds in ALL_DATASETS:
        for a, iid in ALPHA_LEVELS:
            jobs += _jobs(["EHT-CCE"], ["none"], SEEDS,
                          dataset=ds, alpha=a, iid=iid,
                          feature=("resnet18" if ds == "cifar10" else "raw"))
    return jobs


# =====================================================================
#  E3  Sensitivity
# =====================================================================

DEADS = [0.5, 0.6, 0.7, 0.8]
FULLS = [0.85, 0.95, 0.99]


def thresholds():
    jobs = []
    for d in DEADS:
        for f in FULLS:
            jobs += _jobs([f"EHT-CCE|dead={d}|full={f}"], PUB_ATTACKS, SEEDS,
                          dataset="mnist")
    return jobs


def thresholds2():
    """The same tau_dead x tau_full grid on the datasets where it can actually
    bite.  On MNIST the grid is flat to 0.01 pp because honest clique coherence
    (max 0.43) and malicious clique coherence (~1.0) are separated by a gap far
    wider than the range being swept -- so the sweep says nothing there.  The
    thresholds only matter where honest coherence reaches into the swept band,
    which is Fashion-MNIST and the two intrusion-detection sets.
    """
    jobs = []
    for ds in ("fmnist", "rt_iot", "unsw_nb"):
        for d in DEADS:
            for f in FULLS:
                jobs += _jobs([f"EHT-CCE|dead={d}|full={f}"], PUB_ATTACKS,
                              SEEDS3, dataset=ds)
    return jobs


def weights_validation():
    """Fusion-weight selection on the VALIDATION seeds.

    The ablation shows the published w_cce = 3 is not the best setting, but
    reading a better value off the ablation table would be picking a
    hyper-parameter on the test seeds.  This suite re-measures the same grid on
    seeds 100-102 so a recommendation can be made without that leak.
    """
    specs = [f"EHT-CCE|w_cce={w}" for w in (1.0, 2.0, 3.0, 5.0, 8.0, 12.0)]
    specs += ["EHT-CCE|w_align=0.1|w_dir=0.1|w_mag=0.1|w_prox=0.1|w_cce=3.0",
              "EHT-CCE|w_prox=1.0", "EHT-CCE|w_align=1.0"]
    specs += [f"EHT-CCE|clip_factor={c}" for c in (1.0, 1.5, 3.0)]
    specs += [f"EHT-CCE|w_cce=8.0|clip_factor={c}" for c in (1.0, 1.5)]
    specs += [f"EHT-CCE|delta={dl}" for dl in (0.001, 0.01, 0.15)]
    specs += ["EHT-CCE|delta=0.01|w_cce=8.0",
              "EHT-CCE|delta=0.01|clip_factor=1.0",
              "EHT-CCE|delta=0.01|w_cce=8.0|clip_factor=1.0"]
    jobs = []
    for ds in ("mnist", "fmnist"):
        for sp in specs:
            jobs += _jobs([sp], PUB_ATTACKS, VAL_SEEDS, dataset=ds)
    return jobs


def assumed_f():
    jobs = []
    for fa in (2, 4, 6, 8, 10):
        jobs += _jobs(["EHT-CCE", "EHT-v3", "MultiKrum"],
                      PUB_ATTACKS, SEEDS3, dataset="mnist", f_assumed=fa)
    return jobs


# =====================================================================
#  E4  Byzantine ratios and cohort size
# =====================================================================

def byzratio():
    methods = ["EHT-CCE", "EHT-v3", "FedAvg", "Median", "Krum", "MultiKrum",
               "TrimmedMean", "Bulyan", "DnC"]
    jobs = []
    for K in (20, 50):
        for r in (0.10, 0.20, 0.30, 0.40):
            jobs += _jobs(methods, PUB_ATTACKS, SEEDS3,
                          dataset="mnist", K=K, byz_rate=r)
    return jobs


# =====================================================================
#  E5  Adaptive attacks against CCE
# =====================================================================

ADAPTIVE_CASES = [
    ("cosine_cap",     {"target_cos": 0.65}),
    ("cosine_cap",     {"target_cos": 0.50}),
    ("cosine_cap",     {"target_cos": 0.30}),
    ("split_clique",   {"n_cliques": 2, "theta_deg": 45.0}),
    ("split_clique",   {"n_cliques": 3, "theta_deg": 45.0}),
    ("split_clique",   {"n_cliques": 6, "theta_deg": 45.0}),
    ("threshold_aware", {"margin": 0.03}),
]

def _chosen():
    """Repair hyper-parameters as selected on the VALIDATION seeds.

    Falls back to the module defaults until `pick_repair_params.py` has run, so
    the suite is always constructible; once the file exists every reported
    adaptive-attack run uses the validated values.
    """
    import json, os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "report", "repair_params.json")
    d = {"kappa": 6.0, "floor": 0.30, "xround": 0.8,
         "kappa_max": 6.0, "floor_max": 0.30}
    if os.path.exists(path):
        try:
            d.update(json.load(open(path, encoding="utf-8")))
        except Exception:
            pass
    return d


def repair_specs():
    c = _chosen()
    a = f"thr=adaptive|kappa={c['kappa']}|floor={c['floor']}"
    am = f"thr=adaptive|kappa={c.get('kappa_max', c['kappa'])}|floor={c.get('floor_max', c['floor'])}"
    return {
        "EHT-CCE (published)":      "EHT-CCE",
        "CCE repair: coh=max":      "EHT-CCE|coh=max",
        "CCE repair: adaptive thr": f"EHT-CCE|{a}",
        "CCE repair: cross-round":  f"EHT-CCE|xround={c['xround']}",
        "CCE repair: max+adaptive": f"EHT-CCE|coh=max|{am}",
        "CCE repair: all three":    f"EHT-CCE|coh=max|{am}|xround={c['xround']}",
    }


REPAIR_SPECS = repair_specs()

_ADAPTIVE_BASELINES = ["EHT-v3", "CCE-only", "FedAvg", "Median", "MultiKrum",
                       "TrimmedMean", "FoolsGold", "DnC"]


def adaptive():
    methods = list(repair_specs().values()) + _ADAPTIVE_BASELINES
    jobs = []
    # ---- MNIST: the full table, 5 seeds ----
    for atk, ap in ADAPTIVE_CASES:
        for m in methods:
            for s in SEEDS:
                jobs.append(dict(dataset="mnist", method=m, attack=atk,
                                 attack_params=ap, seed=s))
    # fewer colluders than the assumed f (true attackers < f_assumed = 6)
    for na in (2, 3, 4, 5):
        for m in methods:
            for s in SEEDS:
                jobs.append(dict(dataset="mnist", method=m, attack="alie",
                                 n_attackers=na, f_assumed=6, seed=s))
    # the published attacks, so the repairs are checked for regressions
    for m in methods:
        jobs += _jobs([m], PUB_ATTACKS, SEEDS, dataset="mnist")
    # ---- F-MNIST: confirmation on the key cases, 3 seeds ----
    fm = list(repair_specs().values()) + ["EHT-v3", "Median", "MultiKrum", "DnC"]
    for atk, ap in ADAPTIVE_CASES:
        for m in fm:
            for s in SEEDS3:
                jobs.append(dict(dataset="fmnist", method=m, attack=atk,
                                 attack_params=ap, seed=s))
    for m in fm:
        jobs += _jobs([m], ["none", "alie"], SEEDS3, dataset="fmnist")
    return jobs


def adaptive_validation():
    """Hyper-parameter selection for the repairs -- VALIDATION SEEDS ONLY.

    Selection criteria are clean-round false-positive rate and detector AUC.
    Test accuracy is not consulted, and these seeds appear in no reported cell.
    """
    specs = []
    for kappa in (1.5, 2.0, 3.0, 4.0, 6.0, 9.0):
        for floor in (0.20, 0.30, 0.40):
            specs.append(f"EHT-CCE|thr=adaptive|kappa={kappa}|floor={floor}")
            specs.append(f"EHT-CCE|coh=max|thr=adaptive|kappa={kappa}|floor={floor}")
    for beta in (0.5, 0.7, 0.8, 0.9):
        specs.append(f"EHT-CCE|xround={beta}")
    specs += ["EHT-CCE|coh=max", "EHT-CCE"]
    atks = ["none", "alie", ("cosine_cap", {"target_cos": 0.65}),
            ("split_clique", {"n_cliques": 3, "theta_deg": 45.0})]
    jobs = []
    for ds in ("fmnist", "mnist"):
        for sp in specs:
            jobs += _jobs([sp], atks, VAL_SEEDS, dataset=ds)
    return jobs


# =====================================================================
#  E6  CIFAR-10 front-ends
# =====================================================================

def cifar():
    methods = PUB_METHODS + ["CCE-only", "FoolsGold", "DnC", "FLAME"]
    jobs = []
    for feat in ("raw", "randconv", "resnet18"):
        jobs += _jobs(methods, PUB_ATTACKS, SEEDS3,
                      dataset="cifar10", feature=feat)
    return jobs


# =====================================================================
#  E8  Full baseline table on every dataset
# =====================================================================

def baselines():
    methods = PUB_METHODS + ["CCE-only"] + NEW_BASELINES
    jobs = []
    for ds in ALL_DATASETS:
        feat = "resnet18" if ds == "cifar10" else "raw"
        jobs += _jobs(methods, PUB_ATTACKS, SEEDS3, dataset=ds, feature=feat)
    return jobs


def retuned():
    """The validated re-weighting, measured on the REPORTING seeds.

    `weights_validation` selects w_cce on seeds 100-102 against worst-case
    accuracy; this suite then measures that frozen choice on seeds 0-4, where it
    can be compared head-to-head with FLAME.  The ordering matters: the weight
    is chosen before these runs exist, so this is a test measurement and not a
    selection.
    """
    jobs = []
    for ds in ALL_DATASETS:
        feat = "resnet18" if ds == "cifar10" else "raw"
        jobs += _jobs(["EHT-CCE|w_cce=12.0"], PUB_ATTACKS, SEEDS,
                      dataset=ds, feature=feat)
    return jobs


def baselines5():
    """Five-seed head-to-head for the three methods that decide the headline
    comparison.

    The 3-seed grid above puts FLAME ahead of EHT-CCE on worst-case accuracy on
    three datasets.  That is a consequential enough result that it should not
    rest on three seeds, so the contenders are re-run at five.  Seeds 0-2 are
    already computed in `baselines`; only seeds 3-4 are new work.
    """
    jobs = []
    for ds in ALL_DATASETS:
        feat = "resnet18" if ds == "cifar10" else "raw"
        jobs += _jobs(["EHT-CCE", "FLAME", "FLTrust", "MultiKrum"],
                      PUB_ATTACKS, SEEDS, dataset=ds, feature=feat)
    return jobs


# =====================================================================
#  E9  Stronger model settings
# =====================================================================

def models():
    """The published setting is ALREADY a one-hidden-layer ReLU network, not a
    linear model.  This suite adds (a) a genuinely linear head as the weaker end
    point, (b) a wider MLP, and (c) a 4x longer horizon, to show the result is
    not an artefact of the 25-round / 128-unit configuration."""
    methods = ["EHT-CCE", "EHT-v3", "CCE-only", "FedAvg", "Median", "MultiKrum",
               "TrimmedMean", "DnC"]
    jobs = []
    jobs += _jobs(methods, PUB_ATTACKS, SEEDS3, dataset="mnist", model="linear")
    jobs += _jobs(methods, PUB_ATTACKS, SEEDS3, dataset="mnist", hidden=256)
    jobs += _jobs(methods, PUB_ATTACKS, SEEDS3, dataset="mnist", rounds=100)
    return jobs


def cnn():
    """A genuine convolutional model under the identical federated protocol.

    lr = 0.1 instead of the published 0.3: at 0.3 the CNN's clean run reaches
    only 69.0% against 86.6% at 0.1 (measured on the no-attack run, seed 0).
    The rate is a property of the MODEL, chosen once on the clean run and
    applied identically to every aggregator, so it privileges none.
    """
    c = _chosen()
    methods = ["EHT-CCE", "EHT-v3", "CCE-only", "FedAvg", "Median",
               "MultiKrum", "DnC",
               # Convolutional gradients are far more mutually coherent than
               # fully-connected ones (honest clique coherence 0.87-0.95 here
               # against 0.43 on the MLP), so this is the setting where the
               # absolute dead-zone fails hardest -- the repair is run beside it.
               f"EHT-CCE|thr=adaptive|kappa={c['kappa']}|floor={c['floor']}"]
    return _jobs(methods, PUB_ATTACKS, SEEDS2,
                 dataset="mnist", model="cnn", lr=0.1)


# =====================================================================
#  E10  Combined / hardened configuration
#  ---------------------------------------------------------------------
#  The three repairs in E5 (adaptive dead-zone, max-over-clique-size,
#  cross-round accumulation) and the retuned fusion weight in `retuned()`
#  were each validated and reported SEPARATELY -- the paper states they
#  "are not additive" and reports all three rather than a single tuned
#  combination.  That is exactly the gap a reviewer at a top venue will
#  not let past: nothing in the paper shows ONE final, fully-specified
#  method standing up to the FULL threat model (base attacks + every
#  adaptive attack family + fewer-than-f colluders) at once, and nothing
#  puts that combination head-to-head with FLAME/FLTrust under adaptive
#  attack (the adaptive-attack table omits both).
#
#  COMBINED_SPEC folds the adaptive dead-zone (mean-coherence statistic)
#  together with cross-round accumulation and the retuned w_cce=12 into
#  one aggregator string; COMBINED_MAX_SPEC does the same starting from
#  the max-over-clique-size statistic instead.  All four knobs (kappa,
#  floor, xround, w_cce) keep the values each was independently chosen
#  for -- on validation seeds 100-102, never against test accuracy (see
#  pick_repair_params.py and weights_validation()).  `combined_validation`
#  re-checks clean-round false-positive rate for the COMBINATION itself
#  (an interaction the individual selections could not see) before any
#  reporting-seed number is produced.
# =====================================================================

def _combined_specs():
    c = _chosen()
    base = f"thr=adaptive|kappa={c['kappa']}|floor={c['floor']}|xround={c['xround']}|w_cce=12.0"
    basem = (f"coh=max|thr=adaptive|kappa={c.get('kappa_max', c['kappa'])}"
             f"|floor={c.get('floor_max', c['floor'])}|xround={c['xround']}|w_cce=12.0")
    return {
        "EHT-CCE+ (combined)":     f"EHT-CCE|{base}",
        "EHT-CCE+ (max variant)":  f"EHT-CCE|{basem}",
    }


COMBINED_SPECS = _combined_specs()
_COMBINED_NEW_BASELINES = ["FLAME", "FLTrust"]   # absent from adaptive()'s comparator list


def combined_validation():
    """Clean-round FP rate / detector AUC for the COMBINATION, on VAL SEEDS.

    Each knob in COMBINED_SPECS was chosen on seeds 100-102 in isolation;
    this re-measures the combination itself on the same seeds (never the
    reporting seeds 0-4) before any accuracy number from it is reported.
    """
    methods = list(COMBINED_SPECS.values())
    atks = ["none", "alie", ("cosine_cap", {"target_cos": 0.65}),
            ("split_clique", {"n_cliques": 3, "theta_deg": 45.0})]
    jobs = []
    for ds in ("mnist", "fmnist"):
        for sp in methods:
            jobs += _jobs([sp], atks, VAL_SEEDS, dataset=ds)
    return jobs


def combined():
    """The missing single-run: combined method vs the FULL attack suite.

    Reuses the exact attack grid of `adaptive()` (so results merge directly
    with the published adaptive.jsonl cache for the baseline/published rows)
    but runs only the NEW methods: the two combined specs, plus FLAME and
    FLTrust (neither of which appears in the existing adaptive-attack table).
    """
    methods = list(COMBINED_SPECS.values()) + _COMBINED_NEW_BASELINES
    jobs = []
    # ---- MNIST: the full table, 5 seeds (matches adaptive()'s MNIST grid) ----
    for atk, ap in ADAPTIVE_CASES:
        for m in methods:
            for s in SEEDS:
                jobs.append(dict(dataset="mnist", method=m, attack=atk,
                                 attack_params=ap, seed=s))
    for na in (2, 3, 4, 5):
        for m in methods:
            for s in SEEDS:
                jobs.append(dict(dataset="mnist", method=m, attack="alie",
                                 n_attackers=na, f_assumed=6, seed=s))
    for m in methods:
        jobs += _jobs([m], PUB_ATTACKS, SEEDS, dataset="mnist")
    # ---- F-MNIST: confirmation on the key cases, 3 seeds ----
    for atk, ap in ADAPTIVE_CASES:
        for m in methods:
            for s in SEEDS3:
                jobs.append(dict(dataset="fmnist", method=m, attack=atk,
                                 attack_params=ap, seed=s))
    for m in methods:
        jobs += _jobs([m], ["none", "alie"], SEEDS3, dataset="fmnist")
    return jobs


def noniid_combined():
    """Does the hardened config survive the non-IID sweep (E2) as well as
    the published method does?  Combined-spec only, same grid as noniid()."""
    methods = [COMBINED_SPECS["EHT-CCE+ (combined)"]]
    jobs = []
    for a, iid in ALPHA_LEVELS:
        jobs += _jobs(methods, PUB_ATTACKS, SEEDS, dataset="mnist", alpha=a, iid=iid)
    return jobs


def oracle_threshold():
    """The sharpest open question after `combined()`: `threshold_aware` caps
    its clique cosine against the PUBLISHED constant dead-zone (0.70)
    regardless of which defence it faces, so it never actually probed the
    recalibrated per-round threshold EHT-CCE+ runs. `threshold_aware_oracle`
    (core.py) is the adversary that also knows the recalibration MECHANISM
    and computes the round's real effective threshold from the honest stack,
    capping just under THAT. It is a strict generalisation -- against the
    absolute-threshold engine it reduces exactly to `threshold_aware` (no new
    information is available), so EHT-CCE (published) is included as a
    same-number sanity check, not a new result."""
    methods = ["EHT-CCE"] + list(COMBINED_SPECS.values())
    atk = ("threshold_aware_oracle", {"margin": 0.03})
    jobs = []
    jobs += _jobs(methods, [atk], SEEDS, dataset="mnist")
    jobs += _jobs(methods, [atk], SEEDS3, dataset="fmnist")
    return jobs


def byzratio_combined():
    """Does the hardened config survive the Byzantine-ratio sweep (E4) at
    K=20?  Combined-spec only, 3 seeds, matching byzratio()'s seed count."""
    methods = [COMBINED_SPECS["EHT-CCE+ (combined)"]]
    jobs = []
    for r in (0.10, 0.20, 0.30, 0.40):
        jobs += _jobs(methods, PUB_ATTACKS, SEEDS3, dataset="mnist", K=20, byz_rate=r)
    return jobs


# =====================================================================
#  E11  Component-contribution ablation for EHT-CCE+, under the FULL
#  threat model (identical grid to combined()/adaptive()), not the
#  published-attacks-only grid that `retuned()` and `ablation()` use.
#  ---------------------------------------------------------------------
#  Every link in the chain EHT-v3 -> +CCE (=shipped) -> +adaptive-thr ->
#  +cross-round -> +retuned weight -> EHT-CCE+ (all combined) already has
#  a cached run under this exact grid EXCEPT the retuned weight in
#  isolation: `retuned()` only measured w_cce=12 against the six published
#  attacks, never against the adaptive/colluder grid.  This suite fills
#  only that one gap so the whole chain can be read off one table without
#  re-running anything already paid for.
# =====================================================================

def combined_ablation():
    methods = ["EHT-CCE|w_cce=12.0"]
    jobs = []
    for atk, ap in ADAPTIVE_CASES:
        for m in methods:
            for s in SEEDS:
                jobs.append(dict(dataset="mnist", method=m, attack=atk,
                                 attack_params=ap, seed=s))
    for na in (2, 3, 4, 5):
        for m in methods:
            for s in SEEDS:
                jobs.append(dict(dataset="mnist", method=m, attack="alie",
                                 n_attackers=na, f_assumed=6, seed=s))
    for m in methods:
        jobs += _jobs([m], PUB_ATTACKS, SEEDS, dataset="mnist")
    return jobs


# =====================================================================
#  E12  Extend the EHT-CCE+ combined evaluation (so far MNIST + F-MNIST
#  only -- the honest open item flagged after E10) to the three remaining
#  datasets, under the identical full threat model.  3 seeds, matching the
#  "second-dataset confirmation" seed budget documented at module top
#  (CIFAR-10 additionally carries the resnet18 front-end cost of E6).
# =====================================================================

def combined5():
    methods = [COMBINED_SPECS["EHT-CCE+ (combined)"], "EHT-CCE"] + _COMBINED_NEW_BASELINES
    jobs = []
    for ds in ("cifar10", "unsw_nb", "rt_iot"):
        feat = "resnet18" if ds == "cifar10" else "raw"
        for atk, ap in ADAPTIVE_CASES:
            for m in methods:
                for s in SEEDS3:
                    jobs.append(dict(dataset=ds, method=m, attack=atk,
                                     attack_params=ap, seed=s, feature=feat))
        for na in (2, 3, 4, 5):
            for m in methods:
                for s in SEEDS3:
                    jobs.append(dict(dataset=ds, method=m, attack="alie",
                                     n_attackers=na, f_assumed=6, seed=s, feature=feat))
        for m in methods:
            jobs += _jobs([m], PUB_ATTACKS, SEEDS3, dataset=ds, feature=feat)
    return jobs


SUITES = {
    "noniid_geometry": noniid_geometry,
    "ablation": ablation,
    "noniid": noniid,
    "thresholds": thresholds,
    "thresholds2": thresholds2,
    "weights_validation": weights_validation,
    "assumed_f": assumed_f,
    "adaptive_validation": adaptive_validation,
    "adaptive": adaptive,
    "cifar": cifar,
    "baselines": baselines,
    "baselines5": baselines5,
    "retuned": retuned,
    "byzratio": byzratio,
    "models": models,
    "cnn": cnn,
    "combined_validation": combined_validation,
    "combined": combined,
    "noniid_combined": noniid_combined,
    "byzratio_combined": byzratio_combined,
    "oracle_threshold": oracle_threshold,
    "combined_ablation": combined_ablation,
    "combined5": combined5,
}
