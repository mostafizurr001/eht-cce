# EHT-CCE — Entropic Harmony Theory with Cross-Client Coherence Entropy

A Byzantine-robust federated-learning aggregator built on Entropic Harmony
Theory, extended with a new signal — **Cross-Client Coherence Entropy (CCE)** —
that closes the coherent-collusion attack surface (ALIE / IPM / min-max) that
defeats the prior EHT engine and every tested baseline.

## Status: read `report/FINDINGS.md` before quoting any number

This repository holds a Byzantine-robust aggregator (EHT, then CCE) and a long evaluation study of it. The study
(`report/FINDINGS.md`, regenerated from the raw run records in `results_exp/` by `python -m experiments.make_report`)
**narrows and in places contradicts the claims the project started with**, and it is the current record:

* **The original headline does not survive a stronger baseline.** An early table (MNIST, Fashion-MNIST, 30% Byzantine,
  Dirichlet 0.3) showed EHT-CCE with the best worst-case accuracy (75.6% / 74.0%) against FedAvg, Median, Krum,
  Multi-Krum, Trimmed-Mean and EHT-v3. Running FLAME, which had been cited but not run, gives FLAME the better worst
  case on four of five datasets at five seeds.
* **The dead-zone premise is false as stated.** Honest pairwise cosine exceeds 0.6 on all five datasets, and the
  clean-round false-positive rate of the clique statistic is 5.2 to 12.4% on Fashion-MNIST, UNSW-NB15 and RT-IoT2022.
* **An adversary that caps its clique cosine evades CCE** (detector AUC 1.000 to 0.500; 5 to 8 points of residual damage).
* **CIFAR-10 on raw pixels measured noise** (12.2% clean accuracy against 10% chance); it needs a frozen feature front-end.
* **What does hold up:** CCE assigns zero trust to every IPM attacker (AUC 1.000), and the fusion weight was the weak
  point (a fusion weight chosen on separate validation seeds recovers 1.5 to 9.7 points of worst-case accuracy). Among the baselines in the Byzantine-ratio study (Bulyan, DnC, FedAvg, Krum, Median, Multi-Krum, Trimmed-Mean, EHT-v3; FLAME was not in that study) it has the best worst case at every
  Byzantine fraction tested (at 40% Byzantine it holds 80.0% for K=20 where each of those baselines is at or below 17.2%), and removing CCE costs 18.3 points on MNIST
  and 41.4 on Fashion-MNIST. Caveat from the findings: FLAME was run at published defaults while EHT-CCE
  got a weight search, so a fair rematch would tune both.

The older single-run tables in `results_mnist.json`, `results_fmnist.json` and friends are from the first benchmark
(`benchmark_mnist.py`, `run_final.py`) and are kept as the historical record.

## Quick start — download every dataset and run the whole benchmark in one command

```bash
pip install -r requirements.txt

# 1) download ALL five datasets (mnist, fmnist, cifar10, unsw_nb, rt_iot)
python download_data.py

# 2) run the ENTIRE benchmark on every available dataset and generate all figures
python run_all.py
```

`python run_all.py` downloads any missing data, runs all seven methods against all
six attacks on every dataset that is available, and writes every figure to
`figures/`. It is resumable (checkpointed per method×attack) and never aborts the
whole run if one dataset is unreachable — it simply skips it with a warning. Use
`python run_all.py --seeds 3` for a fast pass, `--skip-download` if data is already
present, and `--agg mean` to rank by mean (instead of worst-case) accuracy.

### Figures produced (in `figures/`)

For each dataset: `<ds>_accuracy.png`, `<ds>_precision.png`, `<ds>_f1.png`,
`<ds>_sensitivity.png`, `<ds>_specificity.png` (grouped bar charts, worst-case over
attacks) and `<ds>_heatmap_accuracy.png` (method×attack heatmap). Plus a single
**`model_ranking.png`** ranking all models across all datasets.

### Datasets and download sources

| dataset | source used by `download_data.py` | notes |
|---------|-----------------------------------|-------|
| mnist   | github idx mirror | image, 10-class |
| fmnist  | github idx mirror | image, 10-class |
| cifar10 | github JPG mirror (canonical tarball fallback) | cached as `.npy` on first run; not bundled (run `python download_data.py cifar10`) |
| unsw_nb | github CSV mirror | network-intrusion, imbalanced |
| rt_iot  | UCI ML repo via `ucimlrepo` (id 942), CSV fallbacks | requires open internet to UCI |

If a dataset's host is unreachable from your network, `download_data.py` prints a
clear `FAILED` line for it and continues; the benchmark then runs on whatever
downloaded successfully.

## What CCE is, in one paragraph

The original EHT measured entropy *within* a single gradient — which is
provably blind to sign-flip and, worse, ranks stealthy collusion attackers as the
*most* trustworthy clients (they look clean and aligned). The fix relocates the
entropy-harmony idea to the space where it is true: **across** clients. Honest
non-IID clients are diverse; a colluding attack must submit near-identical updates
to move the aggregate, collapsing the cohort's agreement entropy. CCE scores each
client by the tightness of the fellow-attacker clique it sits in, with an absolute
cosine dead-zone so honest heterogeneity is never penalised. The attackers'
coordination — their weapon — becomes their signature, and they cannot evade it
without scattering (which destroys the attack).

## Layout

```
eht_cce/
  ehtf/                     honest core signals + fusion (reused, unchanged)
    core/entropy.py         align/dir/mag/prox signals; Gram-based subspace (fast, exact)
    core/fusion.py          geometric fusion (annihilation-proof), trust->weights
    core/engine.py          v3 trust engine (baseline EHT-v3)
    core/temporal.py        temporal-persistence signal (available, off by default)
  ehtf_pro/
    coherence.py            *** CCE signal — the contribution ***
    engine.py               *** canonical EHT-CCE engine (the benchmark calls THIS) ***
    aggregate.py            self-correcting reference + weighted geometric median
                            (both REJECTED negative results; retained as off switches)
  benchmark_mnist.py        comparison harness (baselines + EHT variants)
  run_final.py              chunked, checkpointed multi-seed / multi-dataset driver
  run.py                    top-level entrypoint (wraps run_final.py)
  download_data.py          fetch/verify MNIST, Fashion-MNIST, CIFAR-10, UNSW-NB15, and RT-IoT2022
  tests/                    44 unit tests (v3 core + CCE + engine equivalence); all pass once the datasets are downloaded (2 tests skip without them)
  results_mnist.json        locked 10-seed MNIST results
  results_fmnist.json       locked 10-seed Fashion-MNIST results
  METHODS.md                paper-ready methods section
  requirements.txt, LICENSE
realdata/                   NOT included in this repository: `python download_data.py` creates it as a sibling folder (`../realdata`)
```

The EHT-CCE result is produced by `ehtf_pro/engine.py`, which the benchmark calls
directly. `tests/test_engine.py` asserts this engine is byte-identical (<1e-10) to
the explicit reference aggregation, so the documented/tested class is exactly the
one that generates the published numbers — no drift.

## Reproduce

```bash
# 1) install runtime and test dependencies
pip install -r requirements.txt

# 2) run unit and regression tests (includes the new ablation test)
PYTHONPATH=. python -m pytest tests/ -q

# 3) download the supported datasets into ../realdata/
python download_data.py mnist fmnist cifar10 unsw_nb rt_iot

# 4) run the full benchmark for one dataset at a time
#    (chunk by method/attack to fit time limits)
python run_final.py --dataset mnist  --methods FedAvg,Median,Krum,MultiKrum,TrimmedMean,EHT-v3,EHT-CCE --seeds 10
python run_final.py --dataset fmnist --methods FedAvg,Median,Krum,MultiKrum,TrimmedMean,EHT-v3,EHT-CCE --seeds 10
python run_final.py --dataset cifar10 --methods FedAvg,Median,Krum,MultiKrum,TrimmedMean,EHT-v3,EHT-CCE --seeds 10
python run_final.py --dataset unsw_nb --methods FedAvg,Median,Krum,MultiKrum,TrimmedMean,EHT-v3,EHT-CCE --seeds 10
python run_final.py --dataset rt_iot --methods FedAvg,Median,Krum,MultiKrum,TrimmedMean,EHT-v3,EHT-CCE --seeds 10

# 5) optional: run the same benchmark via the wrapper entrypoint
python run.py --dataset mnist --methods FedAvg,Median,Krum,MultiKrum,TrimmedMean,EHT-v3,EHT-CCE --seeds 10
```

### Dataset notes

- MNIST and Fashion-MNIST are downloaded as idx-ubyte.gz files into ../realdata/mnist and ../realdata/fmnist.
- CIFAR-10 is downloaded as a tarball and extracted into ../realdata/cifar10.
- UNSW-NB15 and RT-IoT2022 are downloaded as CSV files into ../realdata/unsw_nb and ../realdata/rt_iot.
- The package also exposes helpers in `data_utils.py` for loading each dataset directly from disk.

### Publication-style ablation workflow

To verify the contribution of the CCE signal for a paper or report, run:

```bash
PYTHONPATH=. python -m pytest tests/test_ablation.py -q
```

This regression test checks that the canonical EHT-CCE engine changes the attacker filtering behavior when the CCE signal is present, which gives a compact, reproducible ablation that can be cited alongside the full benchmark numbers.

## Honesty notes

- Every number is single-run-per-seed. No result healing, no per-cell tuning, no
  test-set leakage. Where EHT-CCE loses a column (by 0.3–1.9pp on non-collusion
  attacks), it is printed as a loss.
- `DEAD=0.70`, `FULL=0.95` in CCE were set from an assumed structural property (honest non-IID gradients do not exceed
  pairwise cosine ~0.6). `report/FINDINGS.md` section 8 tests that assumption and finds it false on all five datasets.
- Two ideas (self-correcting reference; geometric-median aggregation) were measured
  and rejected; they remain as defaulted-off switches so the failures reproduce.
- Scope of the first benchmark: two real image datasets, K=20, linear-model gradients. The later study in `report/`
  extends this to five datasets (including UNSW-NB15 and RT-IoT2022), several model settings, adaptive attacks and a FLAME baseline.
```
