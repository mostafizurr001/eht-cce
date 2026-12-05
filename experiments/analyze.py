"""
Reporting layer: results_exp/*.jsonl -> tables (markdown + CSV) and figures.
============================================================================

Every table the study reports is produced here from the cached run records, so
a number in the write-up can always be traced back to the jobs that produced
it.  Nothing is recomputed or hand-edited.

Conventions
-----------
  worst = min over attacks of the seed-mean accuracy   (the headline metric:
          an adversary picks the attack a defence is weakest against)
  mean  = mean over attacks of the seed-mean accuracy
  clean = the "none" attack column
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
RESULTS_DIR = os.path.join(_PKG, "results_exp")
OUT_DIR = os.path.join(_PKG, "report")
os.makedirs(OUT_DIR, exist_ok=True)

PUB_ATTACKS = ["none", "sign_flip", "scale", "ipm", "alie", "minmax"]


def load(*suites: str) -> pd.DataFrame:
    rows = []
    for s in suites:
        p = os.path.join(RESULTS_DIR, s + ".jsonl")
        if not os.path.exists(p):
            print(f"  (missing {s}.jsonl)")
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(subset="key", keep="last")
    for c in ("alpha", "byz_rate", "accuracy"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "attack_params" in df:
        df["ap"] = df["attack_params"].apply(
            lambda d: "" if not isinstance(d, dict) or not d else
            ",".join(f"{k}={v}" for k, v in sorted(d.items())))
    else:
        df["ap"] = ""
    df["atk"] = df["attack"] + df["ap"].apply(lambda s: f"[{s}]" if s else "")
    return df


def _ok(df):
    return df[df.get("error").isna()] if "error" in df else df


def pivot_acc(df, index, attacks=None, value="accuracy"):
    """seed-averaged `value` with attacks as columns, plus worst/mean."""
    d = _ok(df)
    if attacks is not None:
        d = d[d["atk"].isin(attacks)]
    t = d.pivot_table(index=index, columns="atk", values=value, aggfunc="mean")
    cols = [a for a in (attacks or PUB_ATTACKS) if a in t.columns]
    extra = [c for c in t.columns if c not in cols]
    t = t[cols + extra]
    t["WORST"] = t.min(axis=1)
    t["MEAN"] = t[cols + extra].mean(axis=1)
    return t


def _esc(v) -> str:
    """Method specs contain '|' (the override separator), which is also the
    markdown cell delimiter -- escape it or every spec row shreds its table."""
    if isinstance(v, tuple):
        return " / ".join(_esc(x) for x in v)
    return str(v).replace("|", "\\|")


def md(table: pd.DataFrame, floatfmt="{:.1f}") -> str:
    t = table.copy()
    for c in t.columns:
        if pd.api.types.is_numeric_dtype(t[c]):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    idx_name = t.index.name or ""
    head = "| " + _esc(idx_name) + " | " + " | ".join(_esc(c) for c in t.columns) + " |"
    sep = "|" + "---|" * (len(t.columns) + 1)
    body = "\n".join("| " + _esc(i) + " | " + " | ".join(_esc(v) for v in r) + " |"
                     for i, r in zip(t.index, t.values))
    return "\n".join([head, sep, body])


def write(name: str, title: str, table: pd.DataFrame, note: str = "",
          floatfmt="{:.1f}") -> str:
    table.to_csv(os.path.join(OUT_DIR, name + ".csv"))
    s = f"### {title}\n\n{md(table, floatfmt)}\n"
    if note:
        s += f"\n{note}\n"
    with open(os.path.join(OUT_DIR, name + ".md"), "w", encoding="utf-8") as fh:
        fh.write(s)
    return s


# =====================================================================
#  E1 Ablation
# =====================================================================

def ablation_table(dataset="mnist"):
    from experiments.suites import ABLATION_SPECS
    df = load("ablation")
    if df.empty:
        return ""
    df = df[df["dataset"] == dataset]
    inv = {v: k for k, v in ABLATION_SPECS.items()}
    df = df[df["method"].isin(inv)]
    df["variant"] = df["method"].map(inv)
    t = pivot_acc(df, "variant")
    order = [k for k in ABLATION_SPECS if k in t.index]
    t = t.loc[order]
    base = t.loc["EHT-CCE (full)"] if "EHT-CCE (full)" in t.index else None
    if base is not None:
        t["dWORST"] = t["WORST"] - base["WORST"]
        t["dMEAN"] = t["MEAN"] - base["MEAN"]
    t.index.name = "variant"
    return t


# =====================================================================
#  E2 Non-IID
# =====================================================================

def _alpha_label(r):
    if bool(r.get("iid", False)):
        return "IID"
    a = r["alpha"]
    return f"{a:g}"


ALPHA_ORDER = ["0.05", "0.1", "0.3", "1", "10", "IID"]


def noniid_tables():
    df = load("noniid")
    if df.empty:
        return None, None, None
    df["level"] = df.apply(_alpha_label, axis=1)
    acc = _ok(df).pivot_table(index="level", columns="method",
                              values="accuracy", aggfunc="mean")
    worst = (_ok(df).groupby(["level", "method", "atk"])["accuracy"].mean()
             .groupby(["level", "method"]).min().unstack())
    clean = _ok(df[df["attack"] == "none"])
    fp = clean.pivot_table(index="level", columns="method",
                           values="cce_fp_rate", aggfunc="mean") * 100
    order = [a for a in ALPHA_ORDER if a in acc.index]
    return acc.loc[order], worst.loc[order], (fp.loc[[o for o in order if o in fp.index]]
                                              if not fp.empty else fp)


def honest_geometry():
    df = load("noniid_geometry", "noniid")
    if df.empty:
        return None
    df = _ok(df[df["attack"] == "none"])
    df = df[df["method"].astype(str).str.startswith("EHT-CCE")]
    df["level"] = df.apply(_alpha_label, axis=1)
    cols = {"hcos_mean": "pair cos mean", "hcos_p95": "pair p95",
            "hcos_p99": "pair p99", "hcos_max": "pair max",
            "hcoh_mean": "clique coh mean", "hcoh_p99": "clique coh p99",
            "hcoh_max": "clique coh max", "hmax_p99": "top-1 cos p99",
            "hmax_max": "top-1 cos max",
            "hcos_frac_over_070": "% pairs >0.70",
            "hcoh_frac_over_070": "% clique >0.70",
            "hmax_frac_over_070": "% top-1 >0.70",
            "cce_fp_rate": "CCE FP rate"}
    have = [c for c in cols if c in df.columns]
    t = df.groupby(["dataset", "level"])[have].mean()
    for c in ("hcos_frac_over_070", "hcoh_frac_over_070",
              "hmax_frac_over_070", "cce_fp_rate"):
        if c in t:
            t[c] = t[c] * 100
    t = t.rename(columns=cols)
    idx = [(d, l) for d in ["mnist", "fmnist", "cifar10", "unsw_nb", "rt_iot"]
           for l in ALPHA_ORDER if (d, l) in t.index]
    return t.loc[idx]


# =====================================================================
#  E3 Sensitivity
# =====================================================================

def threshold_grid():
    df = load("thresholds")
    if df.empty:
        return None
    def parse(m):
        d = dict(p.split("=") for p in m.split("|")[1:])
        return float(d["dead"]), float(d["full"])
    df[["dead", "full"]] = df["method"].apply(lambda m: pd.Series(parse(m)))
    per = _ok(df).groupby(["dead", "full", "atk"])["accuracy"].mean()
    worst = per.groupby(["dead", "full"]).min().unstack()
    meant = per.groupby(["dead", "full"]).mean().unstack()
    alie = per.reset_index()
    alie = alie[alie["atk"] == "alie"].pivot(index="dead", columns="full",
                                             values="accuracy")
    clean = _ok(df[df["attack"] == "none"]).groupby(["dead", "full"])["cce_fp_rate"].mean().unstack() * 100
    return worst, meant, alie, clean


def threshold_grid2():
    """The tau_dead x tau_full grid on the datasets where honest coherence
    reaches into the swept band (MNIST's grid is flat -- see threshold_grid)."""
    df = load("thresholds2")
    if df.empty:
        return None

    def parse(m):
        d = dict(q.split("=") for q in m.split("|")[1:])
        return float(d["dead"]), float(d["full"])

    df[["dead", "full"]] = df["method"].apply(lambda m: pd.Series(parse(m)))
    out = {}
    for ds, sub in _ok(df).groupby("dataset"):
        per = sub.groupby(["dead", "full", "atk"])["accuracy"].mean()
        worst = per.groupby(["dead", "full"]).min().unstack()
        meant = per.groupby(["dead", "full"]).mean().unstack()
        a = per.reset_index()
        alie = a[a["atk"] == "alie"].pivot(index="dead", columns="full",
                                           values="accuracy")
        clean = (sub[sub["attack"] == "none"]
                 .groupby(["dead", "full"])["cce_fp_rate"].mean().unstack() * 100)
        out[ds] = (worst, meant, alie, clean)
    return out


def assumed_f_table():
    df = load("assumed_f")
    if df.empty:
        return None
    per = _ok(df).groupby(["method", "f_assumed", "atk"])["accuracy"].mean()
    worst = per.groupby(["method", "f_assumed"]).min().unstack()
    mean = per.groupby(["method", "f_assumed"]).mean().unstack()
    worst.columns = [f"f={int(c)} worst" for c in worst.columns]
    mean.columns = [f"f={int(c)} mean" for c in mean.columns]
    return pd.concat([worst, mean], axis=1)


# =====================================================================
#  E4 Byzantine ratio / cohort size
# =====================================================================

def byz_table():
    df = load("byzratio")
    if df.empty:
        return None
    d = _ok(df)
    per = d.groupby(["K", "byz_rate", "method", "atk"])["accuracy"].mean()
    worst = per.groupby(["K", "byz_rate", "method"]).min().unstack()
    return worst


# =====================================================================
#  E5 Adaptive attacks
# =====================================================================

ADAPTIVE_LABELS = {
    "cosine_cap[target_cos=0.65]": "cosine-cap c=0.65",
    "cosine_cap[target_cos=0.5]": "cosine-cap c=0.50",
    "cosine_cap[target_cos=0.3]": "cosine-cap c=0.30",
    "split_clique[n_cliques=2,theta_deg=45.0]": "split-clique m=2",
    "split_clique[n_cliques=3,theta_deg=45.0]": "split-clique m=3",
    "split_clique[n_cliques=6,theta_deg=45.0]": "split-clique m=6",
    "threshold_aware[margin=0.03]": "threshold-aware",
}


def adaptive_tables(dataset="mnist"):
    df = load("adaptive")
    if df.empty:
        return None, None, None
    df = _ok(df[df["dataset"] == dataset])
    df["case"] = df["atk"].map(ADAPTIVE_LABELS)
    if "n_attackers" in df.columns:
        few = df["n_attackers"].notna()
        if few.any():
            df.loc[few, "case"] = df.loc[few, "n_attackers"].map(
                lambda n: f"ALIE, {int(n)} colluders (f=6)")
    df.loc[df["case"].isna() & df["atk"].isin(PUB_ATTACKS), "case"] = \
        df.loc[df["case"].isna() & df["atk"].isin(PUB_ATTACKS), "atk"]
    acc = df.pivot_table(index="method", columns="case",
                         values="accuracy", aggfunc="mean")
    auc = df.pivot_table(index="method", columns="case",
                         values="auc_cce", aggfunc="mean")
    coh = df.pivot_table(index="method", columns="case",
                         values="coh_mal_mean", aggfunc="mean")
    return acc, auc, coh


# =====================================================================
#  Detector evaluation
# =====================================================================

def detector_table(suites=("ablation", "noniid", "adaptive", "baselines"),
                   method="EHT-CCE", by=("dataset", "atk")):
    df = load(*suites)
    if df.empty:
        return None
    d = _ok(df[df["method"] == method])
    d = d[d["f_true"] > 0] if "f_true" in d else d
    cols = ["auc_cce", "auc_fused", "gate_precision", "gate_recall",
            "gate_f1", "cce_mal_zero_rate", "cce_fp_rate"]
    have = [c for c in cols if c in d.columns]
    t = d.groupby(list(by))[have].mean()
    for c in ("gate_precision", "gate_recall", "gate_f1",
              "cce_mal_zero_rate", "cce_fp_rate"):
        if c in t:
            t[c] = t[c] * 100
    return t.rename(columns={
        "auc_cce": "AUC(CCE)", "auc_fused": "AUC(fused)",
        "gate_precision": "gate P%", "gate_recall": "gate R%",
        "gate_f1": "gate F1%", "cce_mal_zero_rate": "mal CCE=0 %",
        "cce_fp_rate": "benign CCE fired %"})


# =====================================================================
#  Generic per-dataset method table
# =====================================================================

def method_table(suite, dataset=None, feature=None, extra_filter=None):
    df = load(suite)
    if df.empty:
        return None
    d = _ok(df)
    if dataset:
        d = d[d["dataset"] == dataset]
    if feature and "feature" in d:
        d = d[d["feature"] == feature]
    if extra_filter is not None:
        d = extra_filter(d)
    return pivot_acc(d, "method")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    t = ablation_table()
    if t is not None and len(t):
        print(md(t))
