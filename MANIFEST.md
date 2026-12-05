# Manifest — EHT-CCE complete project (with multi-dataset benchmark + figures)

## One-command usage
```
python download_data.py     # download all 5 datasets
python run_all.py           # run whole benchmark on all datasets + make all figures
```

## Contribution
- `ehtf_pro/coherence.py`    — Cross-Client Coherence Entropy signal (the novel contribution)
- `ehtf_pro/engine.py`       — canonical EHT-CCE engine; the benchmark calls this directly

## Rejected ideas (retained as reproducible, defaulted-OFF switches)
- `ehtf_pro/aggregate.py`    — self-correcting reference + geometric-median aggregation

## Reused honest core (from audited v3)
- `ehtf/core/entropy.py`, `fusion.py`, `engine.py`, `temporal.py`

## Data + harness
- `download_data.py`         — ONE command downloads mnist, fmnist, cifar10, unsw_nb, rt_iot
                               (graceful per-dataset SUCCESS/FAILED summary)
- `benchmark_mnist.py`       — all 7 methods; full metric suite (accuracy, precision,
                               f1, sensitivity, specificity) via run_one_metrics();
                               supports image (mnist/fmnist/cifar10) + tabular (unsw/rt_iot)
- `run_final.py`             — checkpointed runner storing the full metric suite per cell
- `run_all.py`               — ONE command: download + benchmark all datasets + figures
- `make_figures.py`          — per-metric bar charts, per-dataset heatmaps, and a single
                               model_ranking.png across all datasets
- `data_utils.py`            — auxiliary dataset loaders

## Figures (figures/)
- `<ds>_accuracy.png`, `<ds>_precision.png`, `<ds>_f1.png`,
  `<ds>_sensitivity.png`, `<ds>_specificity.png`  — per dataset
- `<ds>_heatmap_accuracy.png`                      — method x attack grid
- `model_ranking.png`                              — SINGLE overall ranking image

## Tests (42, all pass)
- test_core, test_coherence, test_engine, test_ablation, test_benchmark_data,
  test_data_utils, test_metrics_figures

## Shipped results
- results_{mnist,fmnist,cifar10,unsw_nb}.json are a SHORT DEMO run (2 seeds, 2 attacks)
  in the new full-metric format, so the figures render out of the box. Regenerate the
  full 10-seed / 6-attack results with `python run_all.py`.

## Environment notes
- RT-IoT2022 downloads via ucimlrepo (UCI id 942); needs open internet to UCI/archive.
- CIFAR-10 uses an adaptive smaller model + capped working set to bound memory; a
  linear model on raw pixels is near chance (~10%) by design — it needs conv features
  for high accuracy, which is out of scope for this aggregator benchmark.
