"""
Choose the CCE-repair hyper-parameters on a VALIDATION split.
=============================================================

The repairs proposed in this study introduce new knobs (the adaptive
threshold's `kappa` and `floor`, the cross-round EMA's `beta`).  New knobs are
exactly where a robustness paper usually leaks the test set, so the selection
is fenced off:

  * Validation runs use seeds 100-102, which appear in NO reported table.
  * The selection criterion NEVER looks at test accuracy.  It is
        maximise  detector AUC under the adaptive attacks
        subject to clean-round false-positive rate <= FP_BUDGET
    both measured on the validation seeds only.
  * The chosen values are then frozen and applied unchanged to the reporting
    seeds.

Run:  python -m experiments.pick_repair_params
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import analyze as A

FP_BUDGET = 0.02          # <= 2% of benign client-rounds may trigger the signal
OUT = os.path.join(A._PKG, "report", "repair_params.json")


def main():
    df = A.load("adaptive_validation")
    if df.empty:
        print("no validation data yet; run the adaptive_validation suite first")
        return 1
    d = A._ok(df)

    clean = d[d["attack"] == "none"]
    attacked = d[d["attack"] != "none"]

    fp = clean.groupby("method")["cce_fp_rate"].mean()
    auc = attacked.groupby("method")["auc_cce"].mean()
    acc_note = attacked.groupby("method")["accuracy"].mean()   # reported, not used

    tab = pd.DataFrame({"val_fp_rate": fp, "val_auc": auc,
                        "(val acc, not used)": acc_note}).dropna(subset=["val_auc"])
    tab = tab.sort_values("val_auc", ascending=False)

    print("\nVALIDATION SELECTION (seeds 100-102; accuracy column is printed "
          "for transparency and plays NO part in the choice)\n")
    print(tab.to_string(float_format=lambda v: f"{v:.4f}"))

    chosen = {}

    def _pick(mask, prefix):
        sub = tab[mask]
        ok = sub[sub["val_fp_rate"] <= FP_BUDGET]
        pool = ok if len(ok) else sub
        if not len(pool):
            return
        best = pool["val_auc"].idxmax()
        kw = dict(q.split("=") for q in best.split("|")[1:] if "=" in q)
        chosen[prefix + "kappa"] = float(kw.get("kappa", 6.0))
        chosen[prefix + "floor"] = float(kw.get("floor", 0.30))
        chosen[prefix + "spec"] = best
        chosen[prefix + "within_budget"] = bool(len(ok))

    is_ad = tab.index.str.contains("thr=adaptive")
    is_max = tab.index.str.contains("coh=max")
    # mean-coherence statistic with the adaptive threshold
    _pick(is_ad & ~is_max, "")
    # max-over-clique-size statistic with the adaptive threshold (its own
    # calibration: the statistic has a different honest distribution)
    _pick(is_ad & is_max, "max_")
    if "max_kappa" in chosen:
        chosen["kappa_max"] = chosen.pop("max_kappa")
        chosen["floor_max"] = chosen.pop("max_floor")

    # --- cross-round EMA: pick beta ---
    xr = tab[tab.index.str.contains("xround")]
    ok = xr[xr["val_fp_rate"] <= FP_BUDGET]
    pool = ok if len(ok) else xr
    if len(pool):
        best = pool["val_auc"].idxmax()
        chosen["xround"] = float(best.split("xround=")[1].split("|")[0])
        chosen["xround_spec"] = best
        chosen["xround_within_budget"] = bool(len(ok))

    chosen["fp_budget"] = FP_BUDGET
    chosen["seeds"] = "100-102"
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(chosen, fh, indent=2)
    print("\nCHOSEN (frozen for all reported runs):")
    print(json.dumps(chosen, indent=2))
    print(f"\n-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
