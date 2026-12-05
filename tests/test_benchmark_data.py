import os
import pytest
import benchmark_mnist as bm

_NEED = lambda d: pytest.mark.skipif(not os.path.isdir(d), reason="dataset not downloaded; run `python download_data.py`")


@_NEED(bm.UNSW_DIR)
def test_load_data_supports_unsw_nb():
    Xtr, ytr, Xte, yte = bm.load_data("unsw_nb", n_train=128, n_test=64)
    assert Xtr.shape[0] == 128
    assert Xte.shape[0] == 64
    assert ytr.shape[0] == 128
    assert yte.shape[0] == 64
    assert Xtr.shape[1] > 0
    assert len(set(ytr.tolist()) | set(yte.tolist())) >= 2
