"""
Parallel job driver with an on-disk result cache.
=================================================

Every experiment in this study is expressed as a list of JOB dictionaries.  A
job is a `Protocol` field-set plus a method spec.  The driver:

  * hashes the job to a cache key, so re-running a script only executes the
    cells that are new (sweeps are additive, never re-run from scratch);
  * executes jobs in a process pool with per-process BLAS threading pinned to
    1, which is the throughput-optimal setting for this workload (many small
    independent runs, each dominated by (20 x 1e5) matrix work);
  * SUMMARISES diagnostics inside the worker -- per-round trust vectors are
    reduced to detector statistics there, so only kilobytes cross the process
    boundary.

Failures are recorded, not swallowed: a job that raises stores its exception
text under "error" and the reporting layer prints it.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

RESULTS_DIR = os.path.join(_PKG, "results_exp")
os.makedirs(RESULTS_DIR, exist_ok=True)


def job_key(job: dict) -> str:
    j = {k: v for k, v in sorted(job.items()) if k != "_tag"}
    return hashlib.sha1(json.dumps(j, sort_keys=True, default=str).encode()).hexdigest()[:16]


# =====================================================================
#  Worker
# =====================================================================

def _init_worker():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    import numpy  # noqa
    from experiments.fastmath import patch
    patch()


def _summarise(diag, malicious: List[int], K: int, attack: str) -> dict:
    """Reduce per-round diagnostics to the statistics the study reports."""
    import numpy as np
    out: dict = {}
    mal = np.zeros(K, bool)
    mal[np.asarray(malicious, dtype=int)] = True

    def _pool(name):
        v = getattr(diag, name)
        return np.stack(v) if v else None

    # ---- detector metrics, pooled over (round, client) ----
    for key, label in (("trust", "fused"), ("cce", "cce")):
        M = _pool(key)
        if M is None:
            continue
        score = 1.0 - M.ravel()                       # high = suspicious
        lab = np.tile(mal, (M.shape[0], 1)).ravel()
        out[f"auc_{label}"] = _auc(score, lab)
        out[f"sep_{label}"] = float(M[:, ~mal].mean() - M[:, mal].mean()) if mal.any() else 0.0
        if mal.any():
            out[f"mal_{label}_mean"] = float(M[:, mal].mean())
        out[f"ben_{label}_mean"] = float(M[:, ~mal].mean())

    F = _pool("flagged")
    if F is not None:
        lab = np.tile(mal, (F.shape[0], 1))
        tp = float((F & lab).sum()); fp = float((F & ~lab).sum())
        fn = float((~F & lab).sum()); tn = float((~F & ~lab).sum())
        out["gate_precision"] = tp / (tp + fp) if (tp + fp) else 0.0
        out["gate_recall"] = tp / (tp + fn) if (tp + fn) else 0.0
        out["gate_fpr"] = fp / (fp + tn) if (fp + tn) else 0.0
        out["gate_f1"] = (2 * out["gate_precision"] * out["gate_recall"] /
                          (out["gate_precision"] + out["gate_recall"])
                          if (out["gate_precision"] + out["gate_recall"]) else 0.0)

    # ---- CCE-specific false positives: the signal FIRING on a benign client ----
    C = _pool("cce")
    if C is not None:
        ben = C[:, ~mal]
        out["cce_fp_rate"] = float((ben < 1.0 - 1e-9).mean())
        out["cce_fp_rate_hard"] = float((ben < 0.5).mean())
        out["cce_ben_min"] = float(ben.min())
        if mal.any():
            m_ = C[:, mal]
            out["cce_mal_mean"] = float(m_.mean())
            out["cce_mal_zero_rate"] = float((m_ <= 1e-9).mean())

    COH = _pool("coh")
    if COH is not None:
        out["coh_ben_mean"] = float(COH[:, ~mal].mean())
        out["coh_ben_p99"] = float(np.percentile(COH[:, ~mal], 99))
        out["coh_ben_max"] = float(COH[:, ~mal].max())
        if mal.any():
            out["coh_mal_mean"] = float(COH[:, mal].mean())
            out["coh_mal_p01"] = float(np.percentile(COH[:, mal], 1))

    # ---- honest-only geometry (the paper's central empirical premise) ----
    for name, tag in (("honest_cos", "hcos"), ("honest_coh", "hcoh"),
                      ("honest_maxcos", "hmax")):
        v = diag.stack(name)
        if v.size:
            out[f"{tag}_mean"] = float(v.mean())
            out[f"{tag}_p50"] = float(np.percentile(v, 50))
            out[f"{tag}_p95"] = float(np.percentile(v, 95))
            out[f"{tag}_p99"] = float(np.percentile(v, 99))
            out[f"{tag}_max"] = float(v.max())
            if tag == "hcos":
                out["hcos_frac_over_070"] = float((v > 0.70).mean())
                out["hcos_frac_over_060"] = float((v > 0.60).mean())
            if tag == "hcoh":
                out["hcoh_frac_over_070"] = float((v > 0.70).mean())
            if tag == "hmax":
                out["hmax_frac_over_070"] = float((v > 0.70).mean())
    return out


def _auc(score, label):
    """ROC-AUC via the rank identity (ties handled by average ranks)."""
    import numpy as np
    label = np.asarray(label, bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = np.asarray(score)[order]
    r = np.arange(1, len(score) + 1, dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    ranks[order] = r
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _run_job(job: dict) -> dict:
    import numpy as np
    from experiments.core import Protocol, run
    from experiments.aggregators import applicable, NotApplicable

    t0 = time.time()
    spec = job["method"]
    pf = {k: v for k, v in job.items() if k not in ("method", "_tag")}
    proto = Protocol(**pf)
    rec = {"key": job_key(job), "method": spec, **pf, "_tag": job.get("_tag", "")}
    try:
        if not applicable(spec, proto.K, proto.assumed_f()):
            rec["error"] = "not_applicable"
            rec["seconds"] = 0.0
            return rec
        m = run(proto, spec, collect=True)
        diag = m.pop("diag", None)
        for k in ("accuracy", "precision", "f1", "sensitivity", "specificity"):
            rec[k] = float(m[k]) * 100.0
        rec["malicious"] = m["malicious"]
        rec["f_true"] = m["f_true"]
        rec["f_assumed"] = m["f_assumed"]
        if diag is not None:
            rec.update(_summarise(diag, m["malicious"], proto.K, proto.attack))
    except NotApplicable as e:
        rec["error"] = f"not_applicable: {e}"
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


# =====================================================================
#  Driver
# =====================================================================

def load_cache(path: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[r["key"]] = r
    return out


def execute(jobs: List[dict], out_name: str, workers: Optional[int] = None,
            force: bool = False, label: str = "") -> List[dict]:
    """Run `jobs`, caching to results_exp/<out_name>.jsonl. Returns all records."""
    import multiprocessing as mp

    path = os.path.join(RESULTS_DIR, out_name + ".jsonl")
    cache = {} if force else load_cache(path)
    todo = [j for j in jobs if job_key(j) not in cache]
    # Group by (dataset, feature, n_train) so each worker reloads data rarely.
    todo.sort(key=lambda j: (str(j.get("dataset", "mnist")),
                             str(j.get("feature", "raw")),
                             int(j.get("n_train", 18000)),
                             str(j.get("method", ""))))
    print(f"[{label or out_name}] {len(jobs)} jobs, {len(jobs)-len(todo)} cached, "
          f"{len(todo)} to run", flush=True)
    if not todo:
        return [cache[job_key(j)] for j in jobs]

    # Memory, not cores, is the binding constraint here (~113 MB of dataset plus
    # ~150 MB of working arrays per worker).
    workers = workers or int(os.environ.get("EHT_WORKERS", "5"))

    # Materialise every dataset this batch needs BEFORE forking, so workers
    # share one read-only mmap instead of racing to build it.
    from experiments.core import get_data
    for spec in sorted({(str(j.get("dataset", "mnist")), str(j.get("feature", "raw")),
                         int(j.get("n_train", 18000)), int(j.get("n_test", 3000)))
                        for j in todo}):
        get_data(spec[0], spec[2], spec[3], spec[1])
    t0 = time.time()
    done = 0
    with open(path, "a", encoding="utf-8") as fh:
        with mp.Pool(workers, initializer=_init_worker, maxtasksperchild=200) as pool:
            for rec in pool.imap_unordered(_run_job, todo, chunksize=1):
                cache[rec["key"]] = rec
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done += 1
                if done % 25 == 0 or done == len(todo):
                    el = time.time() - t0
                    eta = el / done * (len(todo) - done)
                    print(f"  {done}/{len(todo)}  {el:6.0f}s elapsed  ~{eta:5.0f}s left",
                          flush=True)
    bad = [r for r in cache.values() if r.get("error")]
    if bad:
        kinds = {}
        for r in bad:
            kinds[r["error"].split(":")[0]] = kinds.get(r["error"].split(":")[0], 0) + 1
        print(f"  NOTE: {len(bad)} job(s) returned an error: {kinds}", flush=True)
    return [cache[job_key(j)] for j in jobs]


def grid(**axes) -> Iterable[dict]:
    """Cartesian product of named axes -> list of job dicts."""
    import itertools
    keys = list(axes)
    for combo in itertools.product(*[axes[k] for k in keys]):
        yield dict(zip(keys, combo))
