import io
import zipfile

import pandas as pd

import download_data


def test_fetch_rt_iot_writes_csv_from_ucimlrepo(tmp_path, monkeypatch):
    data_root = tmp_path / "realdata"
    monkeypatch.setattr(download_data, "ROOT", data_root)

    class DummyTargets:
        def __init__(self):
            self.features = pd.DataFrame({"f1": [1.0, 2.0], "f2": [3.0, 4.0]})
            self.targets = pd.DataFrame({"label": [0, 1]})

    def fake_fetch_ucirepo(id):
        return type("Repo", (), {"data": DummyTargets()})()

    monkeypatch.setattr(download_data, "fetch_ucirepo", fake_fetch_ucirepo, raising=False)

    download_data.fetch("rt_iot")

    csv_path = data_root / "rt_iot" / "rt-iot2022.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert list(df.columns[:2]) == ["f1", "f2"]
    assert df["label"].tolist() == [0, 1]


def test_fetch_rt_iot_falls_back_to_uci_zip(tmp_path, monkeypatch):
    data_root = tmp_path / "realdata"
    monkeypatch.setattr(download_data, "ROOT", data_root)
    monkeypatch.setattr(download_data, "fetch_ucirepo", None, raising=False)

    def boom_csv(*args, **kwargs):
        raise RuntimeError("csv unavailable")

    monkeypatch.setattr(download_data, "_try_urls", boom_csv)

    payload = b"a,b\n1,2\n" + b"0" * 1_100_000
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("RT_IOT2022", payload)

    monkeypatch.setattr(download_data, "_download_bytes", lambda url, timeout=300: buf.getvalue())

    download_data.fetch("rt_iot")

    csv_path = data_root / "rt_iot" / "rt-iot2022.csv"
    assert csv_path.exists()
    assert csv_path.stat().st_size >= download_data.RT_IOT_CSV_MIN_BYTES


def test_try_urls_rejects_truncated_download(tmp_path, monkeypatch):
    dest = tmp_path / "archive.tar.gz"
    dest.write_bytes(b"x" * 500)  # looks present but too small

    calls = {"n": 0}

    def fake_download(url, path, timeout=180):
        calls["n"] += 1
        path.write_bytes(b"y" * 2_000)

    monkeypatch.setattr(download_data, "_download", fake_download)

    assert download_data._try_urls(["http://example/a"], dest, min_bytes=1000) is True
    assert calls["n"] == 1
    assert dest.stat().st_size == 2000
