#!/usr/bin/env python3
"""
Generate benchmark figures from results_<dataset>.json files.

Produces, under figures/:
  <dataset>_<metric>.png        one grouped bar chart per metric per dataset
                                 (accuracy, precision, f1, sensitivity, specificity),
                                 methods on x, bars = worst-case-over-attacks value
  <dataset>_heatmap_accuracy.png per-attack accuracy heatmap (method x attack)
  model_ranking.png             SINGLE overall ranking image across all datasets

Metrics shown per method are the WORST-CASE over all attacks (the Byzantine-
robustness-relevant summary) unless --agg mean is passed. Everything is read
straight from the JSON the benchmark wrote; no numbers are synthesised here.
"""
import os, sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["accuracy", "precision", "f1", "sensitivity", "specificity"]
METRIC_LABEL = {"accuracy": "Accuracy", "precision": "Precision", "f1": "F1 score",
                "sensitivity": "Sensitivity (Recall)", "specificity": "Specificity"}
DATASET_LABEL = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "cifar10": "CIFAR-10",
                 "unsw_nb": "UNSW-NB15", "rt_iot": "RT-IoT2022"}
METHOD_ORDER = ["FedAvg", "Median", "Krum", "MultiKrum", "TrimmedMean", "EHT-v3", "EHT-CCE"]
ATTACKS = ["none", "sign_flip", "scale", "ipm", "alie", "minmax"]


def _cell_metric(cell, metric):
    """Return mean value for a metric from a result cell, tolerating the old
    accuracy-only [mean,std,min] format."""
    if isinstance(cell, dict):
        if metric in cell:
            return cell[metric][0]
        return None
    if isinstance(cell, list) and metric == "accuracy":
        return cell[0]      # legacy: bare accuracy list
    return None


def load_results():
    out = {}
    for ds in DATASET_LABEL:
        p = f"results_{ds}.json"
        if os.path.exists(p):
            out[ds] = json.load(open(p))
    return out


def method_metric(res, method, metric, agg="worst"):
    """Aggregate a metric for a method across attacks. worst = min over attacks."""
    if method not in res:
        return None
    vals = []
    for a in ATTACKS:
        v = _cell_metric(res[method].get(a), metric)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return min(vals) if agg == "worst" else float(np.mean(vals))


def bar_chart(res, ds, metric, agg, outdir):
    methods = [m for m in METHOD_ORDER if m in res]
    vals = [method_metric(res, m, metric, agg) for m in methods]
    methods = [m for m, v in zip(methods, vals) if v is not None]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    colors = ["#c0392b" if m == "EHT-CCE" else "#7f8c8d" for m in methods]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(methods, vals, color=colors, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(f"{METRIC_LABEL[metric]} (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"{DATASET_LABEL[ds]} — {METRIC_LABEL[metric]} "
                 f"({'worst-case over attacks' if agg=='worst' else 'mean over attacks'})")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20)
    plt.tight_layout()
    path = os.path.join(outdir, f"{ds}_{metric}.png")
    plt.savefig(path, dpi=130); plt.close()
    return path


def heatmap_accuracy(res, ds, outdir):
    methods = [m for m in METHOD_ORDER if m in res]
    M = np.full((len(methods), len(ATTACKS)), np.nan)
    for i, m in enumerate(methods):
        for j, a in enumerate(ATTACKS):
            v = _cell_metric(res[m].get(a), "accuracy")
            if v is not None:
                M[i, j] = v
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(ATTACKS))); ax.set_xticklabels(ATTACKS, rotation=25)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods)
    for i in range(len(methods)):
        for j in range(len(ATTACKS)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"{DATASET_LABEL[ds]} — accuracy (%) by method × attack")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    path = os.path.join(outdir, f"{ds}_heatmap_accuracy.png")
    plt.savefig(path, dpi=130); plt.close()
    return path


def ranking_image(all_res, agg, outdir):
    """
    Single overall ranking across all datasets. Each method's score is the mean
    over available datasets of its worst-case accuracy. Methods sorted best->worst.
    """
    datasets = list(all_res.keys())
    methods = [m for m in METHOD_ORDER if any(m in all_res[d] for d in datasets)]
    scores = {}
    per_ds = {m: [] for m in methods}
    for m in methods:
        for d in datasets:
            v = method_metric(all_res[d], m, "accuracy", agg)
            if v is not None:
                per_ds[m].append(v)
        scores[m] = float(np.mean(per_ds[m])) if per_ds[m] else 0.0
    order = sorted(methods, key=lambda m: scores[m], reverse=True)
    vals = [scores[m] for m in order]
    colors = ["#c0392b" if m == "EHT-CCE" else "#34495e" for m in order]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(range(len(order))[::-1], vals, color=colors,
                   edgecolor="black", linewidth=0.6)
    for i, (m, v) in enumerate(zip(order, vals)):
        rank = i + 1
        ax.text(v + 0.4, len(order) - 1 - i, f"#{rank}  {v:.1f}%",
                va="center", fontsize=9,
                fontweight="bold" if m == "EHT-CCE" else "normal")
    ax.set_yticks(range(len(order))[::-1])
    ax.set_yticklabels(order)
    ax.set_xlim(0, 105)
    ax.set_xlabel(f"Mean {'worst-case' if agg=='worst' else 'mean'} "
                  f"accuracy across datasets: {', '.join(DATASET_LABEL[d] for d in datasets)}")
    ax.set_title("Overall model ranking (Byzantine-robustness: higher is better)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(outdir, "model_ranking.png")
    plt.savefig(path, dpi=140); plt.close()
    return path, order, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", choices=["worst", "mean"], default="worst")
    ap.add_argument("--outdir", default="figures")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    all_res = load_results()
    if not all_res:
        print("No results_<dataset>.json files found. Run the benchmark first.")
        return

    made = []
    for ds, res in all_res.items():
        for metric in METRICS:
            p = bar_chart(res, ds, metric, a.agg, a.outdir)
            if p: made.append(p)
        made.append(heatmap_accuracy(res, ds, a.outdir))

    rank_path, order, scores = ranking_image(all_res, a.agg, a.outdir)
    made.append(rank_path)

    print(f"\nGenerated {len(made)} figures in {a.outdir}/")
    print("\nOverall ranking (mean worst-case accuracy across datasets):")
    for i, m in enumerate(order):
        print(f"  #{i+1}  {m:12s} {scores[m]:.1f}%")


if __name__ == "__main__":
    main()
