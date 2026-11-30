"""Real-world pre-training corpus and held-out zero-shot sets from the Chronos dataset collection.

Source: https://huggingface.co/datasets/autogluon/chronos_datasets (one directory of parquet shards per
dataset; each row is one series with list columns ``timestamp`` and one or more value columns).  Every value
column of every row becomes one univariate float32 series, so multivariate sets (KDD Cup, USHCN, ...) and
univariate sets are handled the same way.

Layout under ``root``::

    root/raw/<name>/<shard>.parquet     downloaded once (``download``), existing files are skipped
    root/<name>.npz                     ``build``: values float32 (concatenated), offsets int64 (n+1), meta json

The registry ``DATASETS`` splits the collection into ``"train"`` (pre-training) and ``"zeroshot"`` (held out
entirely - never touched by pre-training).  Per-dataset caps (``max_files``, ``max_series``, ``max_len``) and
the global step budget of ``build`` keep any one dataset from dominating the corpus.

Usage::

    python -m timestral_kd.fm.corpus --root runs/fm/corpus            # download + build all, print summary
    python -m timestral_kd.fm.corpus --root ... --names nn5 ercot
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HF_REPO = "autogluon/chronos_datasets"
HF_RESOLVE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
HF_TREE = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main/"

SEASON = {"10min": 144, "15min": 96, "30min": 48, "1h": 24, "1D": 7, "1W": 52}


def _ds(freq: str, split: str, max_series: int | None = None, **kw) -> dict:
    return {"freq": freq, "season": SEASON[freq], "split": split, "max_series": max_series, **kw}


# Registry.  Optional keys:
#   columns     value columns to use (default: every numeric list column except ``timestamp``)
#   max_files   download only the first k parquet shards (huge sets)
#   max_len     keep only the most recent max_len steps of each series (long series; more series per budget)
#   subdir      repo directory if it differs from the name
#   licence     as stated on the dataset card (None: card states none)
#   default     False -> registered but not built unless named explicitly (reason in ``note``)
DATASETS: dict[str, dict] = {
    # ---- held-out zero-shot evaluation (never used for pre-training)
    "monash_kdd_cup_2018": _ds("1h", "zeroshot", licence="CC BY 4.0"),
    "monash_pedestrian_counts": _ds("1h", "zeroshot", licence="CC BY 4.0"),
    "exchange_rate": _ds("1D", "zeroshot", licence="MIT"),
    "nn5": _ds("1D", "zeroshot", licence=None),
    "ercot": _ds("1h", "zeroshot", licence=None),
    "monash_australian_electricity": _ds("30min", "zeroshot", licence="CC BY 4.0"),
    "monash_saugeenday": _ds("1D", "zeroshot", licence="CC BY 4.0",
                             note="daily river flow; the Chronos parquet stamps it hourly (timestamp artefact)"),
    "uber_tlc_hourly": _ds("1h", "zeroshot", licence=None),
    # ---- pre-training: sub-hourly
    "electricity_15min": _ds("15min", "train", max_len=35_040, licence="CC BY 4.0"),
    "monash_london_smart_meters": _ds("30min", "train", max_files=1, max_len=17_520, licence="CC BY 4.0"),
    "taxi_30min": _ds("30min", "train", licence="Apache 2.0"),
    # ---- pre-training: hourly
    "monash_electricity_hourly": _ds("1h", "train", licence="CC BY 4.0"),
    "monash_traffic": _ds("1h", "train", licence="CC BY 4.0"),
    "solar_1h": _ds("1h", "train", columns=["power_mw"], licence=None),
    "wind_farms_hourly": _ds("1h", "train", licence="CC BY 4.0"),
    "mexico_city_bikes": _ds("1h", "train", max_len=17_520, licence=None),
    "m4_hourly": _ds("1h", "train", licence=None),
    "monash_rideshare": _ds("1h", "train", columns=["price_mean", "distance_mean", "surge_mean", "api_calls",
                                                    "temp", "rain", "humidity", "clouds", "wind"],
                            licence="CC BY 4.0"),
    "weatherbench_hourly": _ds("1h", "train", subdir="weatherbench_hourly/2m_temperature", max_files=1,
                               max_len=35_064, licence=None, default=False,
                               note="one shard = 250 grid series x ~350k steps in a single ~0.9 GB row group"),
    # ---- pre-training: daily
    "monash_weather": _ds("1D", "train", licence="CC BY 4.0"),
    "ushcn_daily": _ds("1D", "train", max_files=1, max_len=10_000, licence=None),
    "monash_temperature_rain": _ds("1D", "train", columns=["t_mean", "prcp_sum", "t_max", "t_min"],
                                   licence="CC BY 4.0"),
    "m4_daily": _ds("1D", "train", licence=None),
    "wiki_daily_100k": _ds("1D", "train", max_files=1, licence="CC0"),
    "m5": _ds("1D", "train", licence=None),
    "uber_tlc_daily": _ds("1D", "train", licence=None, default=False,
                          note="all 262 series have 181 steps < min_len 320"),
    "wind_farms_daily": _ds("1D", "train", licence="CC BY 4.0"),
}


def names(split: str | None = None, include_optional: bool = False) -> list[str]:
    """Registered dataset names, optionally filtered by split (``"train"`` / ``"zeroshot"``)."""
    return [n for n, d in DATASETS.items()
            if (split is None or d["split"] == split) and (include_optional or d.get("default", True))]


# ----------------------------------------------------------------------------- download
def _remote_files(name: str) -> list[tuple[str, int]]:
    """``[(repo path, size)]`` of the parquet shards of a dataset (Hugging Face tree API)."""
    sub = DATASETS[name].get("subdir", name)
    with urllib.request.urlopen(HF_TREE + sub, timeout=60) as r:
        tree = json.loads(r.read())
    files = sorted((t["path"], int(t.get("size", 0))) for t in tree
                   if t["type"] == "file" and t["path"].endswith(".parquet"))
    k = DATASETS[name].get("max_files")
    return files[:k] if k else files


def _fetch(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def download(name: str, root: str | Path) -> list[Path]:
    """Download the parquet shards of ``name`` to ``root/raw/<name>/`` (cached; existing files are skipped)."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}")
    out_dir = Path(root) / "raw" / name
    done = out_dir / ".complete"
    if done.exists():
        listed = [out_dir / n for n in done.read_text().split()]
        if listed and all(p.exists() for p in listed):
            return listed
    paths = []
    for rel, size in _remote_files(name):
        dest = out_dir / Path(rel).name
        if not (dest.exists() and (size == 0 or dest.stat().st_size == size)):
            _fetch(HF_RESOLVE + rel, dest)
        paths.append(dest)
    done.write_text("\n".join(p.name for p in paths))
    return paths


# ----------------------------------------------------------------------------- load
def _list_column(col) -> list[np.ndarray]:
    """pyarrow (chunked) list column -> list of float64 arrays, nulls as NaN."""
    import pyarrow as pa
    import pyarrow.compute as pc

    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if len(arr) == 0:
        return []
    lengths = pc.fill_null(pc.list_value_length(arr), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    flat = pc.cast(pc.list_flatten(arr), pa.float64()).to_numpy(zero_copy_only=False)
    return np.split(flat, np.cumsum(lengths)[:-1])


def value_columns(schema, name: str | None = None) -> list[str]:
    """Numeric list columns of a parquet schema (``timestamp`` excluded) or the registry override."""
    import pyarrow as pa

    if name is not None and DATASETS.get(name, {}).get("columns"):
        return list(DATASETS[name]["columns"])
    out = []
    for f in schema:
        if f.name == "timestamp" or not (pa.types.is_list(f.type) or pa.types.is_large_list(f.type)):
            continue
        t = f.type.value_type
        if pa.types.is_floating(t) or pa.types.is_integer(t):
            out.append(f.name)
    return out


def _trim_nan(x: np.ndarray) -> np.ndarray:
    ok = np.flatnonzero(np.isfinite(x))
    return x[ok[0]: ok[-1] + 1] if len(ok) else x[:0]


def clean(series: list[np.ndarray], min_len: int = 320, max_len: int | None = None, stats: dict | None = None
          ) -> list[np.ndarray]:
    """Trim leading/trailing NaN, crop to the most recent ``max_len`` steps, drop short / all-NaN / constant.

    ``stats`` (optional dict) receives counts ``n_raw, n_short, n_nan, n_const``.
    """
    st = {"n_raw": 0, "n_short": 0, "n_nan": 0, "n_const": 0}
    out = []
    for x in series:
        st["n_raw"] += 1
        x = np.array(x, np.float64)
        x[~np.isfinite(x)] = np.nan
        x = _trim_nan(x)
        if len(x) == 0:
            st["n_nan"] += 1
            continue
        if max_len is not None and len(x) > max_len:
            x = _trim_nan(x[-max_len:])
        if len(x) < min_len:
            st["n_short"] += 1
            continue
        if np.nanmax(x) == np.nanmin(x):
            st["n_const"] += 1
            continue
        out.append(x.astype(np.float32))
    if stats is not None:
        stats.update(st)
    return out


def _infer_freq(ts) -> str | None:
    """Median spacing of one timestamp list as a pandas offset alias (sanity check against the registry)."""
    import pandas as pd

    t = np.asarray(ts).astype("datetime64[ns]")
    if len(t) < 3:
        return None
    d = pd.Timedelta(int(np.median(np.diff(t).astype(np.int64))), unit="ns")
    try:
        return pd.tseries.frequencies.to_offset(d).freqstr
    except ValueError:
        return str(d)


def read_parquet(paths: list[Path], columns: list[str] | None = None, name: str | None = None
                 ) -> tuple[list[np.ndarray], str | None]:
    """Every value column of every row of the parquet files -> list of float64 arrays (+ inferred freq)."""
    import pyarrow.parquet as pq

    series, freq = [], None
    for p in paths:
        pf = pq.ParquetFile(p)
        cols = columns or value_columns(pf.schema_arrow, name)
        if freq is None and "timestamp" in pf.schema_arrow.names:
            first = pf.read_row_group(0, columns=["timestamp"]).column(0)
            for k in range(min(len(first), 20)):      # first series with >= 3 stamps
                f0 = _infer_freq(first[k].values.to_numpy(zero_copy_only=False))
                if f0:
                    freq = f0
                    break
        for g in range(pf.num_row_groups):
            tab = pf.read_row_group(g, columns=cols)
            for c in cols:
                series.extend(_list_column(tab.column(c)))
    return series, freq


def load(name: str, root: str | Path, min_len: int = 320, seed: int = 0, stats: dict | None = None,
         download_missing: bool = True) -> list[np.ndarray]:
    """1-D float32 series of ``name`` (NaN allowed inside; all-NaN, constant and short series dropped).

    Applies the registry caps ``max_len`` (most recent steps) and ``max_series`` (seeded random subset).
    """
    d = DATASETS[name]
    raw = Path(root) / "raw" / name
    paths = download(name, root) if download_missing else sorted(raw.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet files for {name} under {raw}")
    series, freq = read_parquet(paths, d.get("columns"), name)
    st: dict = {}
    out = clean(series, min_len=min_len, max_len=d.get("max_len"), stats=st)
    if d.get("max_series") and len(out) > d["max_series"]:
        keep = np.sort(np.random.default_rng(seed).choice(len(out), d["max_series"], replace=False))
        out = [out[i] for i in keep]
    st["inferred_freq"] = freq
    if stats is not None:
        stats.update(st)
    return out


# ----------------------------------------------------------------------------- build / load_built
def _budget(series: list[np.ndarray], max_steps: int | None, seed: int) -> list[np.ndarray]:
    """Seeded random subset of whole series whose total length stays within ``max_steps``."""
    if max_steps is None or sum(len(s) for s in series) <= max_steps:
        return series
    order = np.random.default_rng(seed).permutation(len(series))
    keep, total = [], 0
    for i in order:
        if total + len(series[i]) > max_steps:
            continue
        keep.append(i)
        total += len(series[i])
    return [series[i] for i in sorted(keep)]


def save_built(path: str | Path, series: list[np.ndarray], meta: dict) -> Path:
    """Write ``values`` (float32, concatenated), ``offsets`` (int64, n+1) and ``meta`` (json string)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(s) for s in series], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    values = np.concatenate(series).astype(np.float32) if series else np.zeros(0, np.float32)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, values=values, offsets=offsets, meta=np.array(json.dumps(meta)))
    tmp.replace(path)
    return path


def build_one(name: str, root: str | Path, min_len: int = 320, max_steps_per_dataset: int | None = 15_000_000,
              seed: int = 0, force: bool = False, download_s: float | None = None) -> dict:
    """Download, clean, cap and write ``root/<name>.npz``; returns its meta dict."""
    root = Path(root)
    out = root / f"{name}.npz"
    if out.exists() and not force:
        return read_meta(name, root)
    d = DATASETS[name]
    t0 = time.perf_counter()
    paths = download(name, root)
    t_dl = time.perf_counter() - t0 if download_s is None else download_s
    st: dict = {}
    series = load(name, root, min_len=min_len, seed=seed, stats=st, download_missing=False)
    n_clean = len(series)
    series = _budget(series, max_steps_per_dataset if d["split"] == "train" else None, seed)
    meta = {k: v for k, v in d.items() if k != "columns"}
    meta.update(name=name, min_len=min_len, n_series=len(series), n_clean=n_clean,
                total_steps=int(sum(len(s) for s in series)), raw_files=[p.name for p in paths],
                raw_mb=round(sum(p.stat().st_size for p in paths) / 1e6, 2), download_s=round(t_dl, 2),
                build_s=round(time.perf_counter() - t0, 2), max_steps_per_dataset=max_steps_per_dataset, **st)
    save_built(out, series, meta)
    return meta


def build(root: str | Path, names: list[str] | None = None, max_steps_per_dataset: int | None = 15_000_000,
          min_len: int = 320, seed: int = 0, workers: int = 4, force: bool = False) -> list[dict]:
    """Download (``workers`` in parallel) and build every dataset in ``names`` (default: all default ones).

    The step budget applies to pre-training sets only; zero-shot sets are kept complete.
    """
    root = Path(root)
    todo = list(names) if names else _default_names()

    def timed(n):
        t0 = time.perf_counter()
        download(n, root)
        return time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:      # network-bound part in parallel
        t_dl = dict(zip(todo, ex.map(timed, todo)))
    return [build_one(n, root, min_len=min_len, max_steps_per_dataset=max_steps_per_dataset, seed=seed,
                      force=force, download_s=t_dl[n]) for n in todo]


def _default_names() -> list[str]:
    return names()


def read_meta(name: str, root: str | Path) -> dict:
    with np.load(Path(root) / f"{name}.npz") as z:
        return json.loads(str(z["meta"]))


def load_built(name: str, root: str | Path, with_meta: bool = False):
    """Series of a built dataset as 1-D float32 views into one array (``(series, meta)`` if ``with_meta``)."""
    with np.load(Path(root) / f"{name}.npz") as z:
        values, offsets, meta = z["values"], z["offsets"], json.loads(str(z["meta"]))
    series = [values[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    return (series, meta) if with_meta else series


def summary(root: str | Path):
    """``pandas.DataFrame``, one row per built dataset.

    Columns: dataset, freq, season, split, n_series, total_steps, median_len, nan_share, plus the cleaning counts
    (n_raw, n_short, n_const, n_allnan, n_clean), inferred_freq, raw_mb, npz_mb, download_s, licence.
    """
    import pandas as pd

    rows = []
    for p in sorted(Path(root).glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        series, m = load_built(p.stem, root, with_meta=True)
        lens = np.array([len(s) for s in series], np.int64)
        total = int(lens.sum())
        n_nan = int(sum(int(np.isnan(s).sum()) for s in series))
        rows.append({"dataset": p.stem, "freq": m.get("freq"), "season": m.get("season"), "split": m.get("split"),
                     "n_series": len(series), "total_steps": total,
                     "median_len": float(np.median(lens)) if len(lens) else 0.0,
                     "nan_share": n_nan / total if total else float("nan"),
                     "n_raw": m.get("n_raw"), "n_short": m.get("n_short"), "n_const": m.get("n_const"),
                     "n_allnan": m.get("n_nan"), "n_clean": m.get("n_clean"),
                     "inferred_freq": m.get("inferred_freq"), "raw_mb": m.get("raw_mb"),
                     "npz_mb": round(p.stat().st_size / 1e6, 2), "download_s": m.get("download_s"),
                     "licence": m.get("licence") or "not stated"})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["split", "freq", "dataset"]).reset_index(drop=True)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Download and build the Chronos pre-training / zero-shot corpus.")
    ap.add_argument("--root", required=True)
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--max-steps", type=int, default=15_000_000)
    ap.add_argument("--min-len", type=int, default=320)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--csv", help="write the summary table here")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    build(a.root, a.names, max_steps_per_dataset=a.max_steps, min_len=a.min_len, workers=a.workers, force=a.force)
    df = summary(a.root)
    print(df.to_string())
    print(f"total wall-clock {time.perf_counter() - t0:.1f} s")
    if a.csv:
        df.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
