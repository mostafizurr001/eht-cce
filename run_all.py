#!/usr/bin/env python3
"""
ONE-COMMAND FULL BENCHMARK.
===========================
Downloads every dataset, runs every method against every attack on every dataset
that is available, then generates all metric figures and the overall model
ranking image.

    python run_all.py                    # everything, 10 seeds
    python run_all.py --seeds 3          # faster
    python run_all.py --skip-download    # use already-downloaded data
    python run_all.py --agg mean         # rank by mean (not worst-case) accuracy

Resumable: results are checkpointed per (method, attack) cell, so re-running
continues where it stopped. Datasets that fail to download are skipped with a
warning (the run does not abort), so a restricted network still produces a full
set of figures for the datasets it could reach.
"""
import os, sys, argparse, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ALL_DATASETS = ["mnist", "fmnist", "cifar10", "unsw_nb", "rt_iot"]
METHODS = ["FedAvg", "Median", "Krum", "MultiKrum", "TrimmedMean", "EHT-v3", "EHT-CCE"]
ATTACKS = ["none", "sign_flip", "scale", "ipm", "alie", "minmax"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--agg", choices=["worst", "mean"], default="worst")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))

    # 1. download everything (graceful: never aborts the whole run)
    if not a.skip_download:
        print("########## DOWNLOADING DATASETS ##########", flush=True)
        subprocess.run([sys.executable, "download_data.py"], cwd=here)

    # 2. figure out which datasets are actually present
    import benchmark_mnist as bm
    available = []
    for ds in ALL_DATASETS:
        try:
            bm.load_data(ds, n_train=50, n_test=50)
            available.append(ds)
        except Exception as exc:
            print(f"[skip] {ds}: not available ({type(exc).__name__})")
    if not available:
        print("No datasets available. Check your network and re-run download_data.py.")
        return
    print(f"\nRunning benchmark on: {', '.join(available)}\n", flush=True)

    # 3. run the benchmark on each available dataset
    from run_final import run
    for ds in available:
        print(f"\n########## BENCHMARK: {ds} ##########", flush=True)
        run(ds, METHODS, ATTACKS, a.seeds, a.force)

    # 4. generate all figures + ranking
    print("\n########## GENERATING FIGURES ##########", flush=True)
    subprocess.run([sys.executable, "make_figures.py", "--agg", a.agg], cwd=here)
    print("\nAll done. See the figures/ directory.")


if __name__ == "__main__":
    main()
