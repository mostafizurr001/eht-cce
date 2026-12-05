# EHT-CCE evaluation study

A second, independent experiment layer over the published `eht_cce` package.
It does not modify the published code: it imports it, drives it through one
shared protocol, and adds the measurements the original harness did not make.

## Why this layer exists

The published harness (`benchmark_mnist.py`) answers one question — how does
EHT-CCE score against six attacks at one operating point — and answers it with
a single run per seed. This layer answers the questions that decide whether the
method's *argument* holds:

| Question | Suite |
|---|---|
| Which signal actually carries the result? | `ablation` |
| Does the absolute cosine dead-zone survive other skew levels? | `noniid`, `noniid_geometry` |
| How sensitive is it to its two thresholds and to a mis-estimated `f`? | `thresholds`, `assumed_f` |
| What happens at 10–40% adversaries, and at K=50? | `byzratio` |
| Can an attacker who knows CCE evade it? | `adaptive` |
| Does CIFAR-10 learn at all? | `cifar` |
| How good a *detector* is CCE? | (derived from every suite's diagnostics) |
| How does it compare to similarity/clustering defences? | `baselines` |
| Is the result specific to one model or horizon? | `models`, `cnn` |

## Correctness guarantees

Three fast paths were added because the study needs thousands of runs on an
8 GB / 8-core machine. **All three are exact algebraic rewrites, not
approximations**, and this is enforced, not asserted:

* `fastmath.py` — Weiszfeld in coefficient space (the iterate is an affine
  combination of the rows, so distances come from a K×K Gram).
* `fastsignals.py` — the directional signal's principal subspace is never
  materialised; the projection coefficients are computed from K×K Grams.
* index-only partitions + memory-mapped datasets (identical bytes, shared
  pages instead of one private copy per worker).

`python experiments/test_equivalence.py` checks the rewrites against the
published functions. The stronger check is end-to-end: a *pristine* process
that imports only `benchmark_mnist` (no `experiments.*` at all) and the fast
process agree on **24/24 (method, attack, seed) accuracies to 0.00e+00**.
Net effect: 31 s → 6.3 s per run, same numbers.

## Running it

```bash
python -m experiments.run_suite --dry all          # job counts only
python -m experiments.run_suite ablation noniid    # run some suites
python -m experiments.run_suite all                # run everything
python -m experiments.pick_repair_params           # validation-split selection
python -m experiments.make_report                  # tables + figures
```

Results accumulate in `results_exp/<suite>.jsonl`, keyed by a hash of the job,
so a suite can be extended and re-run without recomputing finished cells.
`report/FINDINGS.md` and `report/figs/` are regenerated from those files, so no
number in the write-up is hand-copied.

`EHT_WORKERS` sets the pool size (default 5). On the machine this study ran on,
throughput peaks at 2–4 workers: the workload is memory-bandwidth bound on a
16 MB cohort matrix, and 7 workers are no faster than 4.

## Layout

```
core.py            protocol, data, model, attacks, the instrumented FL loop
aggregators.py     every defence behind one interface, incl. the new baselines
suites.py          the job lists (and the seed-budget rationale)
runner.py          process pool + on-disk result cache
analyze.py         jsonl -> tables
figures.py         tables -> figures
make_report.py     writes report/FINDINGS.md
fastmath.py        exact Weiszfeld rewrite
fastsignals.py     exact Gram-space signal rewrites
cifar_features.py  frozen CIFAR-10 front-ends (random-conv, ImageNet ResNet-18)
torch_cnn.py       the convolutional model setting
test_equivalence.py guards all of the above
```

## Method specs

A defence is named by a string with optional overrides, so an ablation row is
data rather than a code path:

```
EHT-CCE                                  the published method
EHT-CCE|signals=align,dir,mag,prox       leave-one-out (= EHT-v3)
EHT-CCE|dead=0.6|full=0.99               threshold grid
EHT-CCE|w_cce=1.0                        fusion weights
EHT-CCE|coh=max|thr=adaptive|xround=0.8  the proposed repairs
EHT-CCE-geom / EHT-CCE-corrected         the two rejected switches
```
