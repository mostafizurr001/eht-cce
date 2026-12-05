#!/usr/bin/env python3
"""
Top-level entrypoint. Thin wrapper over run_final.py.

Examples
--------
  python run.py --dataset mnist  --methods EHT-CCE --seeds 10
  python run.py --dataset fmnist --methods FedAvg,Median,Krum,MultiKrum,TrimmedMean,EHT-v3,EHT-CCE --seeds 10
"""
import runpy, sys
if __name__ == "__main__":
    sys.argv[0] = "run_final.py"
    runpy.run_path("run_final.py", run_name="__main__")
