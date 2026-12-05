#!/usr/bin/env python3
"""
Download ALL benchmark datasets into ../realdata/ with a single command:

    python download_data.py                 # downloads all five
    python download_data.py mnist cifar10   # or a subset

Supported datasets and sources:
  mnist    : idx-ubyte.gz image files (github mirror)
  fmnist   : Fashion-MNIST idx-ubyte.gz (github mirror)
  cifar10  : CIFAR-10 pickle tarball (mirrors), converted to .npy arrays;
             falls back to a per-class JPG github archive
  unsw_nb  : UNSW-NB15 train/test CSVs (github mirror)
  rt_iot   : RT-IoT2022 via the official UCI ML repo (ucimlrepo, id=942),
             with Hugging Face CSV and UCI zip fallbacks

The script is idempotent (skips files already present) and reports a clear
per-dataset SUCCESS/FAILED summary at the end instead of aborting the whole run
when one source is unreachable behind a restricted network.
"""
import io
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "realdata"

IDX_FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]
IDX_SOURCES = {
    "mnist": "https://raw.githubusercontent.com/fgnt/mnist/master",
    "fmnist": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion",
}

ALL_DATASETS = ["mnist", "fmnist", "cifar10", "unsw_nb", "rt_iot"]

# Official CIFAR-10 python tarball is ~162.6 MB (md5 c58f30108f718f92721af3b95e74349a).
CIFAR10_TAR_MIN_BYTES = 150_000_000
CIFAR10_TAR_URLS = [
    "https://github.com/Digital-Media/cv_data/releases/download/cifar-10/cifar-10-python.tar.gz",
    "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
]

RT_IOT_CSV_MIN_BYTES = 1_000_000
RT_IOT_CSV_URLS = [
    "https://huggingface.co/datasets/michaelmallari/rt-iot2022/resolve/main/rt-iot2022.csv",
]
RT_IOT_ZIP_URL = "https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip"

try:  # module-level so tests can monkeypatch it; optional at runtime
    from ucimlrepo import fetch_ucirepo
except Exception:  # pragma: no cover - dependency may be absent
    fetch_ucirepo = None


def _download(url, dest, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response, open(dest, "wb") as fh:
        shutil.copyfileobj(response, fh)


def _download_bytes(url, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def _remove_if_exists(path):
    if path.exists():
        path.unlink()


def _try_urls(urls, dest, min_bytes=1000):
    """Download dest from the first working URL; reject truncated/corrupt files."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return True
    if dest.exists():
        print(f"    removing truncated {dest.name} ({dest.stat().st_size} bytes)")
        _remove_if_exists(dest)
    last = None
    for url in urls:
        try:
            print(f"    fetching {dest.name} <- {url}")
            _download(url, dest)
            size = dest.stat().st_size if dest.exists() else 0
            if size >= min_bytes:
                return True
            print(f"      truncated download ({size} bytes < {min_bytes}); discarding")
            _remove_if_exists(dest)
            last = RuntimeError(f"truncated download from {url}: {size} bytes")
        except Exception as exc:  # pragma: no cover - network specific
            last = exc
            print(f"      failed: {exc}")
            _remove_if_exists(dest)
    if last:
        raise last
    return False


# --------------------------------------------------------------------------
def fetch_idx(dataset):
    out = ROOT / dataset
    out.mkdir(parents=True, exist_ok=True)
    base = IDX_SOURCES[dataset]
    for f in IDX_FILES:
        dest = out / f
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"    have {f}")
            continue
        _download(f"{base}/{f}", dest)


def _cache_cifar_from_pickle(out, x_path, y_path):
    import pickle
    base = out / "cifar-10-batches-py"
    xs, ys = [], []
    for name in ["data_batch_1", "data_batch_2", "data_batch_3",
                 "data_batch_4", "data_batch_5", "test_batch"]:
        with open(base / name, "rb") as fh:
            b = pickle.load(fh, encoding="latin1")
        xs.append(np.asarray(b["data"], dtype=np.uint8))
        ys.append(np.asarray(b["labels"], dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(ys)
    np.save(x_path, X)
    np.save(y_path, y)
    print(f"    cached cifar10 from pickle: X={X.shape}")


def _cache_cifar_from_jpg_mirror(x_path, y_path):
    from PIL import Image
    data = _download_bytes(
        "https://github.com/YoongiKim/CIFAR-10-images/archive/refs/heads/master.tar.gz")
    classes = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
    cls_idx = {c: i for i, c in enumerate(classes)}
    xs, ys = [], []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.lower().endswith(".jpg"):
                continue
            parts = m.name.split("/")
            # .../<split>/<class>/<file>.jpg
            if len(parts) < 3:
                continue
            cls = parts[-2]
            if cls not in cls_idx:
                continue
            img = Image.open(tf.extractfile(m)).convert("RGB")
            xs.append(np.asarray(img, dtype=np.uint8).reshape(-1))  # 32*32*3 = 3072
            ys.append(cls_idx[cls])
    if not xs:
        raise RuntimeError("JPG mirror archive contained no CIFAR images")
    X = np.stack(xs).astype(np.uint8)
    y = np.asarray(ys, dtype=np.int64)
    np.save(x_path, X)
    np.save(y_path, y)
    print(f"    cached cifar10 from JPG mirror: X={X.shape}, y={y.shape}")


def fetch_cifar10(dataset="cifar10"):
    """
    Download CIFAR-10 as a pickle tarball (with mirrors), extract batches, and
    cache compact .npy arrays. Falls back to a per-class JPG github archive.
    """
    out = ROOT / "cifar10"
    out.mkdir(parents=True, exist_ok=True)
    x_path, y_path = out / "cifar10_X.npy", out / "cifar10_y.npy"
    if x_path.exists() and y_path.exists():
        print("    have cifar10_X.npy / cifar10_y.npy")
        return

    archive = out / "cifar-10-python.tar.gz"
    got_pickle = False
    try:
        _try_urls(CIFAR10_TAR_URLS, archive, min_bytes=CIFAR10_TAR_MIN_BYTES)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(out)
        got_pickle = True
    except Exception as exc:
        print(f"    pickle tarball unavailable ({exc}); using github JPG mirror")
        _remove_if_exists(archive)

    if got_pickle:
        _cache_cifar_from_pickle(out, x_path, y_path)
        return

    _cache_cifar_from_jpg_mirror(x_path, y_path)


def fetch_unsw_nb(dataset="unsw_nb"):
    out = ROOT / "unsw_nb"
    out.mkdir(parents=True, exist_ok=True)
    files = [
        ("train.csv", ["https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv"]),
        ("test.csv",  ["https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv"]),
    ]
    for name, urls in files:
        dest = out / name
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"    have {name}")
            continue
        _try_urls(urls, dest)


def _extract_rt_iot_from_uci_zip(dest):
    """Download the official UCI zip and write the CSV payload to dest."""
    print(f"    fetching {dest.name} <- {RT_IOT_ZIP_URL}")
    data = _download_bytes(RT_IOT_ZIP_URL, timeout=300)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = [n for n in zf.namelist() if not n.endswith("/")]
        if not members:
            raise RuntimeError("UCI RT-IoT2022 zip is empty")
        # Prefer a CSV-named member; otherwise take the largest payload.
        csv_members = [n for n in members if n.lower().endswith(".csv")]
        if csv_members:
            member = csv_members[0]
        else:
            member = max(members, key=lambda n: zf.getinfo(n).file_size)
        with zf.open(member) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)
    if not dest.exists() or dest.stat().st_size < RT_IOT_CSV_MIN_BYTES:
        _remove_if_exists(dest)
        raise RuntimeError("UCI zip did not yield a usable RT-IoT2022 CSV")


def fetch_rt_iot(dataset="rt_iot"):
    out = ROOT / "rt_iot"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "rt-iot2022.csv"
    if dest.exists() and dest.stat().st_size >= RT_IOT_CSV_MIN_BYTES:
        print("    have rt-iot2022.csv")
        return
    if dest.exists():
        print(f"    removing truncated rt-iot2022.csv ({dest.stat().st_size} bytes)")
        _remove_if_exists(dest)

    # Official path: UCI ML repo (RT-IoT2022 is id 942).
    try:
        if fetch_ucirepo is None:
            raise RuntimeError("ucimlrepo is not installed")
        import pandas as pd
        repo = fetch_ucirepo(id=942)
        feats = pd.DataFrame(repo.data.features).reset_index(drop=True)
        tgts = pd.DataFrame(repo.data.targets).reset_index(drop=True)
        pd.concat([feats, tgts], axis=1).to_csv(dest, index=False)
        print(f"    cached rt_iot via ucimlrepo: rows={len(feats)}")
        return
    except Exception as exc:
        print(f"    ucimlrepo path failed ({exc}); trying CSV/zip fallbacks")
        _remove_if_exists(dest)

    try:
        _try_urls(RT_IOT_CSV_URLS, dest, min_bytes=RT_IOT_CSV_MIN_BYTES)
        print(f"    cached rt_iot via Hugging Face CSV ({dest.stat().st_size} bytes)")
        return
    except Exception as exc:
        print(f"    CSV fallback failed ({exc}); trying official UCI zip")
        _remove_if_exists(dest)

    _extract_rt_iot_from_uci_zip(dest)
    print(f"    cached rt_iot via UCI zip ({dest.stat().st_size} bytes)")


FETCHERS = {
    "mnist": fetch_idx, "fmnist": fetch_idx, "cifar10": fetch_cifar10,
    "unsw_nb": fetch_unsw_nb, "rt_iot": fetch_rt_iot,
}


def fetch(dataset):
    if dataset in IDX_SOURCES:
        return fetch_idx(dataset)
    if dataset in FETCHERS:
        return FETCHERS[dataset](dataset)
    raise ValueError(f"unknown dataset: {dataset}")


if __name__ == "__main__":
    datasets = sys.argv[1:] or ALL_DATASETS
    results = {}
    for ds in datasets:
        print(f"[{ds}]")
        try:
            fetch(ds)
            results[ds] = "SUCCESS"
        except Exception as exc:
            results[ds] = f"FAILED: {exc}"
            print(f"    !! {results[ds]}")
    print("\n=== download summary ===")
    for ds, status in results.items():
        print(f"  {ds:10s} {status}")
    n_ok = sum(1 for v in results.values() if v == "SUCCESS")
    print(f"  {n_ok}/{len(results)} datasets ready in {ROOT}")
