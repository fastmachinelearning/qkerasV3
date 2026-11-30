"""Chronos corpus loader (examples/timestral/timestral_kd/fm/corpus.py) on small fake parquet files, no network."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples", "timestral"))

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from timestral_kd.fm import corpus  # noqa: E402


def _stamps(n, start="2020-01-01", step="h"):
    return np.arange(np.datetime64(start), np.datetime64(start) + n * np.timedelta64(1, step),
                     np.timedelta64(1, step)).astype("datetime64[ms]")


def _write(path, cols: dict, n_rows: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path, row_group_size=max(1, n_rows // 2))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Registers two fake datasets (univariate + multivariate) with pre-placed raw parquet files."""
    rng = np.random.default_rng(0)
    uni = [rng.normal(size=500).tolist(),                          # ok
           [1.0] * 400,                                             # constant -> dropped
           rng.normal(size=100).tolist(),                           # short -> dropped
           [None] * 400,                                            # all NaN -> dropped
           [None] * 50 + rng.normal(size=380).tolist() + [None] * 30,   # trimmed to 380 -> kept
           (np.arange(1000) % 7).astype(float).tolist()]           # long, cropped by max_len
    uni[0][10] = None                                               # internal NaN stays
    _write(tmp_path / "raw" / "fake_uni" / "train-00000-of-00001.parquet",
           {"id": [f"s{i}" for i in range(len(uni))],
            "timestamp": [_stamps(len(x)).tolist() for x in uni],
            "target": uni}, len(uni))
    n = 400
    _write(tmp_path / "raw" / "fake_multi" / "train-00000-of-00001.parquet",
           {"id": ["a", "b"], "timestamp": [_stamps(n, step="D").tolist()] * 2,
            "x": [rng.normal(size=n).tolist(), rng.normal(size=n).tolist()],
            "y": [rng.integers(0, 9, n).tolist(), [3] * n],                    # int column, one constant
            "lat": [1.0, 2.0]}, 2)                                             # scalar column ignored
    for name in ("fake_uni", "fake_multi"):
        (tmp_path / "raw" / name / ".complete").write_text("train-00000-of-00001.parquet")
    monkeypatch.setitem(corpus.DATASETS, "fake_uni", corpus._ds("1h", "train", max_len=600, licence="CC0"))
    monkeypatch.setitem(corpus.DATASETS, "fake_multi", corpus._ds("1D", "zeroshot"))
    monkeypatch.setattr(corpus, "_remote_files", lambda name: pytest.fail("network access attempted"))
    return tmp_path


def test_registry_split_and_seasons():
    zs = set(corpus.names("zeroshot"))
    assert {"monash_kdd_cup_2018", "monash_pedestrian_counts", "exchange_rate", "nn5", "ercot",
            "monash_australian_electricity", "monash_saugeenday", "uber_tlc_hourly"} == zs
    assert not zs & set(corpus.names("train"))
    assert "training_corpus" not in corpus.DATASETS
    for d in corpus.DATASETS.values():
        assert d["season"] == corpus.SEASON[d["freq"]]
        assert d["split"] in ("train", "zeroshot")
    assert corpus.SEASON == {"10min": 144, "15min": 96, "30min": 48, "1h": 24, "1D": 7, "1W": 52}


def test_load_cleans_and_caps(fake):
    st = {}
    s = corpus.load("fake_uni", fake, min_len=320, stats=st)
    assert [len(x) for x in s] == [500, 380, 600]
    assert all(x.dtype == np.float32 and x.ndim == 1 for x in s)
    assert np.isnan(s[0][10]) and np.isfinite(s[1][[0, -1]]).all()
    assert st["n_raw"] == 6 and st["n_const"] == 1 and st["n_short"] == 1 and st["n_nan"] == 1
    assert st["inferred_freq"] in ("h", "H", "1h")
    np.testing.assert_array_equal(s[2], (np.arange(400, 1000) % 7).astype(np.float32))   # most recent steps


def test_multivariate_every_value_column_is_a_series(fake):
    s = corpus.load("fake_multi", fake, min_len=320)
    assert len(s) == 3                                   # x(a), x(b), y(a); y(b) constant
    assert all(len(x) == 400 for x in s)


def test_max_series_seeded(fake, monkeypatch):
    monkeypatch.setitem(corpus.DATASETS["fake_uni"], "max_series", 2)
    a = corpus.load("fake_uni", fake, seed=1)
    b = corpus.load("fake_uni", fake, seed=1)
    assert len(a) == 2 and all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))


def test_build_roundtrip_budget_and_summary(fake):
    metas = corpus.build(fake, ["fake_uni", "fake_multi"], max_steps_per_dataset=1000, workers=1)
    assert metas[0]["total_steps"] <= 1000 and metas[0]["n_clean"] == 3
    assert metas[1]["total_steps"] == 1200                # zero-shot sets are never budget-capped
    ref = corpus.load("fake_multi", fake)
    got, meta = corpus.load_built("fake_multi", fake, with_meta=True)
    assert meta["split"] == "zeroshot" and meta["season"] == 7
    assert all(np.array_equal(x, y) for x, y in zip(ref, got))
    df = corpus.summary(fake)
    assert list(df.columns[:8]) == ["dataset", "freq", "season", "split", "n_series", "total_steps",
                                    "median_len", "nan_share"]
    row = df.set_index("dataset").loc["fake_multi"]
    assert row.n_series == 3 and row.total_steps == 1200 and row.median_len == 400 and row.nan_share == 0
    # cached: a second build does not rewrite
    mtime = (fake / "fake_uni.npz").stat().st_mtime_ns
    corpus.build(fake, ["fake_uni"], workers=1)
    assert (fake / "fake_uni.npz").stat().st_mtime_ns == mtime


def test_download_skips_existing(fake, monkeypatch):
    calls = []
    monkeypatch.setattr(corpus, "_fetch", lambda url, dest, retries=3: calls.append(url))
    paths = corpus.download("fake_uni", fake)
    assert [p.name for p in paths] == ["train-00000-of-00001.parquet"] and calls == []
    (fake / "raw" / "fake_uni" / ".complete").unlink()          # no marker: consult the (fake) remote listing
    monkeypatch.setattr(corpus, "_remote_files", lambda name: [("fake_uni/train-00000-of-00001.parquet", 0),
                                                               ("fake_uni/train-00001-of-00001.parquet", 10)])
    corpus.download("fake_uni", fake)
    assert calls == [corpus.HF_RESOLVE + "fake_uni/train-00001-of-00001.parquet"]
