"""
Figures for the EHT-CCE evaluation study.
=========================================

Colour follows one validated system throughout:
  * categorical identity -> fixed slot order, never cycled, legend always present
  * magnitude (heatmaps) -> ONE hue, light->dark
  * one y-axis per panel; two measures of different scale get two panels
The categorical order below passes the adjacent-pair CVD and normal-vision
gates on a light surface; heatmap cells carry printed values so the colour is
never the only channel.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
FIG_DIR = os.path.join(_PKG, "report", "figs")
os.makedirs(FIG_DIR, exist_ok=True)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8985"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
             "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.size": 9,
    "axes.edgecolor": "#d8d7d2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.grid": True,
    "grid.color": "#ececE8", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 150,
})


def _save(fig, name):
    p = os.path.join(FIG_DIR, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p}")
    return p


# =====================================================================

def threshold_heatmap(worst: pd.DataFrame, clean_fp: pd.DataFrame | None = None,
                      alie: pd.DataFrame | None = None,
                      name="fig_threshold_heatmap.png",
                      suptitle="CCE dead-zone sensitivity (MNIST; "
                               "red box = published 0.70/0.95)"):
    """DEAD x FULL grid.  Magnitude -> one hue, values printed in every cell."""
    # min_span keeps a FLAT grid looking flat.  Auto-scaling a grid whose cells
    # differ by 0.01 pp paints a dramatic gradient over nothing, which is the
    # single most misleading thing a heatmap can do.
    panels = [("Worst-case accuracy (%)", worst, 10.0)]
    if alie is not None:
        panels.append(("ALIE accuracy (%)", alie, 10.0))
    if clean_fp is not None:
        panels.append(("Clean-round CCE\nfalse-positive rate (%)", clean_fp, 2.0))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.1))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, T, min_span) in zip(axes, panels):
        V = T.values.astype(float)
        lo, hi = float(np.nanmin(V)), float(np.nanmax(V))
        if hi - lo < min_span:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - min_span / 2, mid + min_span / 2
        im = ax.imshow(V, cmap=SEQ, aspect="auto", vmin=lo, vmax=hi)
        ax.set_xticks(range(T.shape[1]), [f"{c:g}" for c in T.columns])
        ax.set_yticks(range(T.shape[0]), [f"{r:g}" for r in T.index])
        ax.set_xlabel(r"$\tau_{full}$")
        ax.set_ylabel(r"$\tau_{dead}$")
        spread = float(np.nanmax(V) - np.nanmin(V))
        flat = "\nspread {:.2f} pp".format(spread) if spread < min_span else ""
        ax.set_title(title + flat, fontsize=9, pad=8)
        for i in range(T.shape[0]):
            for j in range(T.shape[1]):
                v = V[i, j]
                if np.isnan(v):
                    continue
                rel = (v - lo) / (hi - lo + 1e-9)
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if rel > 0.55 else INK)
        ax.grid(False)
        # mark the published operating point
        if 0.70 in list(T.index) and 0.95 in list(T.columns):
            ax.add_patch(plt.Rectangle(
                (list(T.columns).index(0.95) - .5, list(T.index).index(0.70) - .5),
                1, 1, fill=False, edgecolor="#e34948", linewidth=2.2))
    fig.suptitle(suptitle, fontsize=10, y=1.06, color=INK)
    fig.tight_layout()
    return _save(fig, name)


# =====================================================================

def honest_cosine(geom: pd.DataFrame, name="fig_honest_cosine.png"):
    """Honest-only gradient agreement vs label skew, per dataset.

    The absolute dead-zone at 0.70 is the paper's load-bearing assumption, so
    it is drawn as a rule on every panel and the measured distribution is shown
    against it.
    """
    datasets = [d for d in ["mnist", "fmnist", "cifar10", "unsw_nb", "rt_iot"]
                if d in geom.index.get_level_values(0)]
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(2.55 * n, 2.9), sharey=True)
    if n == 1:
        axes = [axes]
    order = ["0.05", "0.1", "0.3", "1", "10", "IID"]
    for ax, ds in zip(axes, datasets):
        sub = geom.loc[ds]
        lv = [l for l in order if l in sub.index]
        x = np.arange(len(lv))
        med = sub.loc[lv, "pair cos mean"].values
        p95 = sub.loc[lv, "pair p95"].values
        p99 = sub.loc[lv, "pair p99"].values
        mx = sub.loc[lv, "pair max"].values
        ax.fill_between(x, med, p99, color=SERIES[0], alpha=0.16, linewidth=0)
        ax.plot(x, mx, color=SERIES[1], lw=2, marker="o", ms=4, label="max pair")
        ax.plot(x, p99, color=SERIES[0], lw=2, marker="o", ms=4, label="p99 pair")
        ax.plot(x, med, color=SERIES[2], lw=2, marker="o", ms=4, label="mean pair")
        if "clique coh max" in sub.columns:
            ax.plot(x, sub.loc[lv, "clique coh max"].values, color=SERIES[6],
                    lw=2, ls="--", marker="s", ms=3.5, label="max clique coh")
        ax.axhline(0.70, color="#e34948", lw=1.6, ls=":")
        ax.set_xticks(x, lv, rotation=45, fontsize=7.5)
        ax.set_title(ds, fontsize=9)
        ax.set_xlabel("Dirichlet " + r"$\alpha$", fontsize=8)
    axes[0].set_ylabel("honest pairwise cosine")
    axes[0].set_ylim(-0.1, 1.02)
    axes[-1].text(len(order) - 1.2, 0.73, r"$\tau_{dead}=0.70$", color="#e34948",
                  fontsize=7.5, ha="right")
    axes[0].legend(fontsize=7.5, loc="upper left", ncol=1)
    fig.suptitle("Honest-client gradient agreement vs label skew "
                 "(no attack; the premise CCE's absolute threshold rests on)",
                 fontsize=10, y=1.05, color=INK)
    fig.tight_layout()
    return _save(fig, name)


# =====================================================================

def adaptive_damage(acc: pd.DataFrame, methods: list, cases: list,
                    clean_col: str = "none",
                    name="fig_adaptive_damage.png"):
    """How much each adaptive attack COSTS each defence, in points.

    Plotted as damage (that defence's own clean accuracy minus its accuracy
    under the attack) rather than as raw accuracy.  Raw accuracy for these runs
    lives in a 10-point band near 80%, so a zero-based bar chart of it is
    unreadable and a truncated one would exaggerate; damage has a true zero, so
    the bars carry their own meaning and the axis needs no trick.
    """
    methods = [m for m in methods if m in acc.index]
    cases = [c for c in cases if c in acc.columns]
    x = np.arange(len(cases))
    w = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(0.92 * len(cases) + 2.6, 3.6))
    for i, m in enumerate(methods):
        base = float(acc.loc[m, clean_col]) if clean_col in acc.columns else np.nan
        dmg = base - acc.loc[m, cases].values
        ax.bar(x + i * w - 0.4 + w / 2, dmg, w * 0.86, label=m,
               color=SERIES[i % len(SERIES)], edgecolor=SURFACE, linewidth=1.0)
    ax.axhline(0, color="#c9c8c3", lw=1.0)
    ax.set_xticks(x, cases, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("accuracy lost vs own clean run (pp)")
    ax.legend(fontsize=7.5, ncol=min(3, len(methods)),
              loc="lower left", bbox_to_anchor=(0, 1.02))
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, name)


# =====================================================================

def byz_curves(worst: pd.DataFrame, methods: list, name="fig_byzratio.png"):
    """Worst-case accuracy vs Byzantine ratio, one panel per cohort size."""
    Ks = sorted(worst.index.get_level_values(0).unique())
    fig, axes = plt.subplots(1, len(Ks), figsize=(3.2 * len(Ks), 3.0), sharey=True)
    if len(Ks) == 1:
        axes = [axes]
    for ax, K in zip(axes, Ks):
        sub = worst.loc[K]
        rr = sorted(sub.index.get_level_values(0).unique())
        for i, m in enumerate(methods):
            if m not in sub.columns:
                continue
            ax.plot([r * 100 for r in rr], sub.loc[rr, m].values, lw=2,
                    marker="o", ms=4, color=SERIES[i % len(SERIES)], label=m)
        ax.set_title(f"K = {int(K)} clients", fontsize=9)
        ax.set_xlabel("Byzantine clients (%)")
    axes[0].set_ylabel("worst-case accuracy (%)")
    axes[0].legend(fontsize=7.5, ncol=2, loc="lower left")
    fig.suptitle("Worst-case accuracy across attacks vs adversary fraction "
                 "(MNIST)", fontsize=10, y=1.04, color=INK)
    fig.tight_layout()
    return _save(fig, name)


# =====================================================================

def detector_bars(t: pd.DataFrame, value="AUC(CCE)", name="fig_detector.png",
                  title="CCE as a detector"):
    fig, ax = plt.subplots(figsize=(max(4.5, 0.42 * len(t)), 3.0))
    v = t[value].values.astype(float)
    labels = [" / ".join(str(x) for x in i) if isinstance(i, tuple) else str(i)
              for i in t.index]
    ax.bar(np.arange(len(v)), v, 0.72, color=SERIES[0],
           edgecolor=SURFACE, linewidth=1.2)
    ax.axhline(0.5, color="#e34948", lw=1.4, ls=":")
    ax.text(len(v) - 0.4, 0.515, "chance", color="#e34948", fontsize=7.5, ha="right")
    ax.set_xticks(np.arange(len(v)), labels, rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel(value)
    ax.set_ylim(0, 1.04)
    ax.set_title(title, fontsize=10)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, name)
