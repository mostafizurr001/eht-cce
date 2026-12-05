"""CLI: python -m experiments.run_suite <suite> [<suite> ...] [--workers N] [--force]"""
from __future__ import annotations
import os
# Pin BLAS threading BEFORE numpy is imported anywhere.  This module is the
# spawn entry point re-imported by every worker on Windows, so setting it here
# covers parent and children alike.  Without it each of N workers opens a full
# BLAS thread pool and the pool oversubscribes the machine ~4x (measured: 17.5 s
# median per job instead of 4.5 s).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse, sys, time, warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from experiments.runner import execute
from experiments.suites import SUITES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    names = list(SUITES) if a.suites == ["all"] else a.suites
    t0 = time.time()
    for n in names:
        if n not in SUITES:
            raise SystemExit(f"unknown suite {n}; have {list(SUITES)}")
        jobs = SUITES[n]()
        if a.dry:
            print(f"{n}: {len(jobs)} jobs")
            continue
        execute(jobs, n, workers=(a.workers or None), force=a.force, label=n)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
