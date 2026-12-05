# EHT-CCE evaluation study — what is here

Everything in this directory is regenerated from `../results_exp/*.jsonl` (included in this repository) by
`python -m experiments.make_report`. No number is hand-copied.

| File | What it is |
|---|---|
| `FINDINGS.md` | The full results document — eleven sections, every table and figure. Start here. |
| `repair_params.json` | The CCE-repair hyper-parameters, and the validation seeds they were chosen on. |
| `tab_*.csv` | Every table, machine-readable. |
| `figs/*.png` | Figures. |

## The six results that change what the paper should claim

*(One is a fix, not a problem — see 4.)*

1. **The premise behind the absolute dead-zone is false as stated, and it fails
   across *datasets*, not across skew levels.** Honest pairwise cosine exceeds
   0.6 on all five datasets (max 0.69–0.99). The narrower clique-coherence
   statistic stays low on MNIST and CIFAR-10 (0.43, 0.45, both 0.0% false
   positives) but reaches 0.73–0.85 on Fashion-MNIST, UNSW-NB15 and RT-IoT2022,
   where the clean-round false-positive rate is 5.2–12.4%. The failure is worst
   *near IID*, which is the opposite of the paper's reasoning, and worst of all
   on convolutional gradients (0.87–0.95, up to 14.6%).

2. **The "coordinate or scatter" dilemma does not hold.** An adversary that caps
   its clique cosine at *c* keeps √*c* of its malicious direction and takes zero
   CCE penalty. Scattering does cost it leverage — against FedAvg the capped
   attack is 6.8 points *weaker* than plain ALIE — but against EHT-CCE it is 7.3
   points *stronger*, because the defence loses more by going blind. Residual
   damage 5–8 points; detector AUC 1.000 → 0.500.

3. **The headline "best worst-case accuracy of any method" does not survive a
   stronger baseline.** FLAME — cited by the paper, never run — has the better
   worst case on four of five datasets at five seeds (decisively on MNIST and
   Fashion-MNIST), and it assumes no knowledge of *f*.

4. **But the weakness that loses that comparison is not CCE — and fixing it
   closes the gap.** On IPM, CCE assigns exactly zero trust to 100% of attackers
   (AUC 1.000) and the fusion readmits 58% of them. IPM is EHT-CCE's worst column
   on all five datasets, so this single behaviour sets the headline number.
   Selecting a corrected fusion weight on validation seeds (`w_cce = 12`) and
   then measuring it on the reporting seeds recovers +9.7 / +4.0 / +9.1 / +1.5 /
   +6.1 points of worst-case accuracy, puts EHT-CCE ahead of FLAME on four of
   five datasets and level on the fifth, and gives it the best mean accuracy on
   all five. Tighter norm clipping does *not* help, which also rules out the
   obvious explanation for FLAME's edge. Caveat: FLAME ran at published defaults
   while EHT-CCE got a weight search, so a fair rematch would tune both — what
   this shows is that the gap was a configuration artefact, not a limit of CCE.

5. **CIFAR-10 was measuring noise.** Clean accuracy on raw pixels is 12.2%
   against a 10% chance level. With a frozen random-conv front-end it is 41.7%,
   with frozen ImageNet ResNet-18 features 77.9%. Only then is the CIFAR-10
   column a robustness result at all.

6. **Where the method genuinely wins, it wins by a lot.** Best worst case at
   every Byzantine fraction and both cohort sizes, and the margin *widens* with
   the adversary: at 40% it holds 80.0% (K=20) and 77.8% (K=50) where every
   baseline falls below 17.2% and 12.4%. Best worst case in all four model
   settings, including the CNN. Removing CCE costs 18.3 points on MNIST and
   41.4 on Fashion-MNIST.

## Reproducing

```bash
cd ..                                       # the eht_cce package root
python -m experiments.run_suite --dry all   # job counts
python -m experiments.run_suite all         # ~9 h on 4 workers, 8 GB
python -m experiments.pick_repair_params    # validation-split selection
python -m experiments.make_report           # regenerates this directory
```

`python experiments/test_equivalence.py` checks that the study's fast paths
reproduce the published engine exactly; the stronger check is end-to-end, where
a process importing only `benchmark_mnist` and one importing the study harness
agree on 24/24 accuracies to 0.00e+00.

## Honest-evaluation discipline

* Reporting seeds 0–4; validation seeds 100–102, which appear in no reported
  cell. Two selections were made, both on the validation seeds only and both
  frozen before the corresponding test runs existed: the recalibrated
  dead-zone's `kappa`/`floor`, chosen against clean-round false-positive rate
  and detector AUC; and the fusion weight `w_cce`, chosen against worst-case
  accuracy *on the validation seeds*. No selection consulted a reporting seed.
* Seed counts vary by suite (5 where variance threatens a conclusion, 3 or 2
  elsewhere) and every table states which. Nothing is reported as a single run.
* Losses are reported at the same precision as wins.
* Of 11,000+ runs the only recorded failures are Bulyan's `K ≥ 4f+3`
  non-applicability, which is a stated precondition rather than an error.
