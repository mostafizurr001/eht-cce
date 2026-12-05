"""Tests for the full-metric benchmark path and figure generation."""
import os, sys, json, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import benchmark_mnist as bm


def test_macro_metrics_perfect_prediction():
    y = np.array([0, 1, 2, 0, 1, 2])
    m = bm._macro_metrics(y, y, 3)
    assert abs(m["accuracy"] - 1.0) < 1e-9
    assert abs(m["precision"] - 1.0) < 1e-9
    assert abs(m["f1"] - 1.0) < 1e-9
    assert abs(m["sensitivity"] - 1.0) < 1e-9
    assert abs(m["specificity"] - 1.0) < 1e-9


def test_macro_metrics_keys_and_bounds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 200); p = rng.integers(0, 4, 200)
    m = bm._macro_metrics(y, p, 4)
    for k in ["accuracy", "precision", "f1", "sensitivity", "specificity"]:
        assert k in m and 0.0 <= m[k] <= 1.0


@pytest.mark.skipif(not os.path.isdir(bm.MNIST_DIR), reason="MNIST not downloaded; run `python download_data.py mnist`")
def test_run_one_metrics_returns_full_suite():
    data = bm.load_data("mnist", n_train=2000, n_test=800)
    m = bm.run_one_metrics("none", 0, "EHT-CCE", data)
    assert set(m) == {"accuracy", "precision", "f1", "sensitivity", "specificity"}
    assert m["accuracy"] > 0.5  # sanity: trains something on clean MNIST


def test_specificity_higher_than_sensitivity_under_imbalance():
    # With many classes, a wrong prediction still gives high per-class TNR,
    # so macro specificity should exceed macro sensitivity for a weak model.
    rng = np.random.default_rng(1)
    y = rng.integers(0, 10, 500); p = rng.integers(0, 10, 500)
    m = bm._macro_metrics(y, p, 10)
    assert m["specificity"] > m["sensitivity"]


def test_figure_generation_from_results(tmp_path):
    import make_figures
    # minimal fake results file in the new full-metric format
    res = {"FedAvg": {}, "EHT-CCE": {}}
    for meth in res:
        for a in make_figures.ATTACKS:
            base = 60 if meth == "FedAvg" else 80
            res[meth][a] = {k: [float(base), 1.0, float(base - 2)]
                            for k in make_figures.METRICS}
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        json.dump(res, open("results_mnist.json", "w"))
        all_res = make_figures.load_results()
        assert "mnist" in all_res
        outdir = tmp_path / "figs"; outdir.mkdir()
        p = make_figures.bar_chart(all_res["mnist"], "mnist", "f1", "worst", str(outdir))
        assert p and os.path.exists(p)
        rank, order, scores = make_figures.ranking_image(all_res, "worst", str(outdir))
        assert os.path.exists(rank)
        assert order[0] == "EHT-CCE"  # higher scores rank first
    finally:
        os.chdir(cwd)
