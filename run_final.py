#!/usr/bin/env python3
"""
Chunked, checkpointed benchmark runner. For every (method, attack) cell it stores
the FULL metric suite (accuracy, precision, f1, sensitivity, specificity), each as
[mean, std, min] over seeds. Writes results_<dataset>.json incrementally so no
progress is lost. Idempotent: re-running skips completed cells unless --force.

Backward compatible: older result files that stored a bare [mean,std,min]
accuracy list per attack are still readable by the figure/summary tooling.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import benchmark_mnist as bm

METRIC_KEYS = ["accuracy", "precision", "f1", "sensitivity", "specificity"]


def run(dataset, methods, attacks, seeds, force=False):
    data = bm.load_data(dataset)
    path = f"results_{dataset}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()
    for m in methods:
        res.setdefault(m, {})
        for a in attacks:
            cell = res[m].get(a)
            done = isinstance(cell, dict) and all(k in cell for k in METRIC_KEYS)
            if done and not force:
                continue
            runs = [bm.run_one_metrics(a, s, m, data) for s in range(seeds)]
            cell = {}
            for k in METRIC_KEYS:
                vals = np.array([r[k] * 100 for r in runs])
                cell[k] = [float(vals.mean()), float(vals.std()), float(vals.min())]
            res[m][a] = cell
            json.dump(res, open(path, "w"), indent=2)
            print(f"[{time.time()-t0:5.0f}s] {dataset} {m:11s} {a:10s} "
                  f"acc={cell['accuracy'][0]:.1f} f1={cell['f1'][0]:.1f} "
                  f"prec={cell['precision'][0]:.1f} sens={cell['sensitivity'][0]:.1f} "
                  f"spec={cell['specificity'][0]:.1f}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--attacks", default="none,sign_flip,scale,ipm,alie,minmax")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(a.dataset, a.methods.split(","), a.attacks.split(","), a.seeds, a.force)
