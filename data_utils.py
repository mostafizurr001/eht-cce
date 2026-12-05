#!/usr/bin/env python3
"""Helpers for loading the bundled and downloaded benchmark datasets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "realdata"


def _ensure_dataset(dataset: str) -> Path:
    path = ROOT / dataset
    if not path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {path}")
    return path


def _read_tabular_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(path)
        except Exception:
            return pd.read_csv(path)
    return pd.read_csv(path)


def _find_dataset_file(data_dir: Path, names: list[str]) -> Path | None:
    for name in names:
        candidate = data_dir / name
        if candidate.exists():
            return candidate
    return None


def load_cifar10(limit: int | None = None):
    """Load CIFAR-10 data from the extracted batches on disk."""
    data_dir = _ensure_dataset("cifar10")
    batch_dir = data_dir / "cifar-10-batches-py"
    if batch_dir.exists():
        data_dir = batch_dir

    meta = data_dir / "batches.meta"  # present after extraction
    if not meta.exists():
        raise FileNotFoundError("CIFAR-10 metadata not found. Run python download_data.py cifar10 first.")

    import pickle

    with open(meta, "rb") as fh:
        meta_data = pickle.load(fh, encoding="latin1")
    label_names = meta_data["label_names"]

    xs, ys = [], []
    for batch_name in ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5", "test_batch"]:
        batch_path = data_dir / batch_name
        if not batch_path.exists():
            continue
        with open(batch_path, "rb") as fh:
            batch = pickle.load(fh, encoding="latin1")
        xs.append(np.asarray(batch["data"], dtype=np.float32))
        ys.append(np.asarray(batch["labels"], dtype=np.int64))

    X = np.vstack(xs).reshape(-1, 3, 32, 32)
    y = np.concatenate(ys)
    if limit is not None:
        X, y = X[:limit], y[:limit]
    return X, y, label_names


def load_unsw_nb(limit: int | None = None):
    """Load UNSW-NB15 data from CSV or parquet files in realdata/unsw_nb."""
    data_dir = _ensure_dataset("unsw_nb")
    train_path = _find_dataset_file(data_dir, ["train.csv", "train.parquet"])
    test_path = _find_dataset_file(data_dir, ["test.csv", "test.parquet"])
    if train_path is None or test_path is None:
        raise FileNotFoundError("UNSW-NB15 files not found. Run python download_data.py unsw_nb first.")

    train_df = _read_tabular_file(train_path)
    test_df = _read_tabular_file(test_path)
    df = pd.concat([train_df, test_df], ignore_index=True)
    if limit is not None:
        df = df.iloc[:limit]
    return df


def load_rt_iot(limit: int | None = None):
    """Load RT-IoT2022 data from realdata/rt_iot/rt-iot2022.csv."""
    data_dir = _ensure_dataset("rt_iot")
    csv_path = _find_dataset_file(data_dir, ["rt-iot2022.csv", "rt_iot.csv", "rt-iot2022.parquet"])
    if csv_path is None:
        raise FileNotFoundError("RT-IoT2022 data not found. Run python download_data.py rt_iot first.")

    df = _read_tabular_file(csv_path)
    if limit is not None:
        df = df.iloc[:limit]
    return df
