"""Zero-shot evaluation harness for forecasting foundation models (Chronos-style protocol).

Every model is a *forecaster*: a callable ``f(x) -> q`` that maps raw, NaN-free contexts
``x`` float32 ``(N, ctx)`` to raw-space quantiles ``q`` float32 ``(N, hor, 3)`` at the knots
``(0.1, 0.5, 0.9)``.  The forecasters built here carry ``ctx`` (the context they use; longer
inputs are cropped to the last ``ctx`` steps) and ``hor`` attributes.

Protocol (per dataset)

* windows: the last ``n_windows`` forecast windows of every series (rolling origin from the
  end, stride ``hor``), NaN-free only; at most ``max_series`` series (seeded choice).  All
  models are scored on the *same* windows: the windows are cut with the longest context any
  model needs (512 for Timestral-5M ctx 512) and every model sees the tail it uses.
* MASE: mean over windows of ``mean|median - y| / scale`` with ``scale`` the in-context
  seasonal-naive MAE over the last ``scale_ctx`` (= 256, the student context) steps
  (:func:`timestral_kd.data.mase`).  Windows whose scale is 0 (flat context) are dropped.
* WQL: weighted quantile loss over the three knots (:func:`timestral_kd.data.wql`).
* coverage_80: fraction of targets inside the P10-P90 band.
* aggregate: geometric mean over datasets of each model's MASE and WQL relative to the
  seasonal-naive baseline (as in the Chronos benchmark).

Example::

    from timestral_kd.fm import zeroshot as zs
    data = zs.load_held_out()                           # downloads 8 parquet files once
    fc = {"seasonal_naive": None,                       # None -> seasonal naive with the dataset season
          "student": zs.student_forecaster("runs/students/kdd/B_d16_L1_b3_ci_p70")}
    df = zs.evaluate(fc, data, max_series=500)
    print(zs.aggregate(df))
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .. import data as dd

KNOTS = (0.1, 0.5, 0.9)

# held-out datasets (autogluon/chronos_datasets) -> seasonal period (hourly 24, 30 min 48, daily 7).
# monash_saugeenday is a daily river-flow series although its parquet timestamps are hourly.
HELD_OUT = {
    "monash_kdd_cup_2018": 24,
    "monash_pedestrian_counts": 24,
    "exchange_rate": 7,
    "nn5": 7,
    "ercot": 24,
    "monash_australian_electricity": 48,
    "monash_saugeenday": 7,
    "uber_tlc_hourly": 24,
}
_HF = "https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/main/{name}/train-00000-of-00001.parquet"


class Forecaster(Protocol):
    def __call__(self, x: np.ndarray) -> np.ndarray: ...


class _Fn:
    """Forecaster wrapper: crops the context to ``ctx`` steps and checks the output shape."""

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray], ctx: int | None, hor: int, name: str):
        self.fn, self.ctx, self.hor, self.name = fn, ctx, hor, name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.ctx is not None:
            if x.shape[1] < self.ctx:
                raise ValueError(f"{self.name}: needs {self.ctx} context steps, got {x.shape[1]}")
            x = x[:, -self.ctx:]
        if len(x) == 0:
            return np.zeros((0, self.hor, len(KNOTS)), np.float32)
        q = np.asarray(self.fn(x), np.float32)
        assert q.shape == (len(x), self.hor, len(KNOTS)), (self.name, q.shape)
        return q

    def __repr__(self):
        return f"Forecaster({self.name}, ctx={self.ctx}, hor={self.hor})"


def _knot_index(knots, wanted=KNOTS) -> list[int]:
    k = [round(float(v), 6) for v in knots]
    missing = [w for w in wanted if round(w, 6) not in k]
    if missing:
        raise ValueError(f"model knots {list(knots)} lack {missing}")
    return [k.index(round(w, 6)) for w in wanted]


# ----------------------------------------------------------------------------- data
def fetch_parquet(name: str, cache_dir: str | Path | None = None) -> Path:
    """Local copy of ``autogluon/chronos_datasets/<name>`` (one parquet file, downloaded once)."""
    from .. import paths

    cache = Path(cache_dir) if cache_dir is not None else paths.data_dir() / "raw" / "chronos"
    path = cache / f"{name}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(_HF.format(name=name), tmp)
        tmp.replace(path)
    return path


def load_parquet_series(path: str | Path, max_gap: int = 3) -> list[np.ndarray]:
    """Chronos parquet -> list of 1-D float32 series.

    Every array-valued column except ``timestamp`` (``target`` or several value columns) of every
    row is one series.  Gaps up to ``max_gap`` steps are linearly interpolated (as the package's
    KDD loader); longer gaps stay NaN and the windows touching them are skipped.
    """
    import pandas as pd

    df = pd.read_parquet(path)
    cols = [c for c in df.columns if c != "timestamp" and len(df) and isinstance(df[c].iloc[0], (np.ndarray, list))]
    out = []
    for _, row in df.iterrows():
        for c in cols:
            s = np.asarray(row[c], np.float64)
            out.append((dd._fill_short_gaps(s, max_gap) if max_gap > 0 else s).astype(np.float32))
    return out


def load_held_out(names=None, cache_dir=None, max_gap: int = 3) -> dict:
    """``{name: (series_list, season)}`` for the held-out datasets (default: all of :data:`HELD_OUT`)."""
    names = list(names or HELD_OUT)
    return {n: (load_parquet_series(fetch_parquet(n, cache_dir), max_gap), HELD_OUT[n]) for n in names}


def windows(series_list, ctx: int = 256, hor: int = 64, n_windows: int = 1, stride: int | None = None,
            max_series: int | None = None, seed: int = 0, min_std: float = 1e-6):
    """The last ``n_windows`` NaN-free forecast windows of every series (rolling origin from the end).

    Forecast origins are ``T - hor, T - hor - stride, ...``; windows touching a NaN or with a flat
    context (std < ``min_std``) are skipped and the walk continues further back until
    ``n_windows`` are found.  With ``max_series`` a seeded random subset of the series that have
    at least one window is kept.  Returns ``x (N, ctx)``, ``y (N, hor)``, ``sid (N,)`` (index into
    ``series_list``), ordered by series, then time.
    """
    stride = stride or hor
    per = {}
    for i, s in enumerate(series_list):
        s = np.asarray(s, np.float32).reshape(-1)
        got = []
        for end in range(len(s), ctx + hor - 1, -stride):
            w = s[end - ctx - hor:end]
            if not np.isfinite(w).all() or np.std(w[:ctx]) < min_std:
                continue
            got.append(w)
            if len(got) == n_windows:
                break
        if got:
            per[i] = got[::-1]
    keep = sorted(per)
    if max_series is not None and len(keep) > max_series:
        keep = sorted(np.random.default_rng(seed).choice(keep, max_series, replace=False).tolist())
    ws = [(i, w) for i in keep for w in per[i]]
    if not ws:
        return np.zeros((0, ctx), np.float32), np.zeros((0, hor), np.float32), np.zeros(0, int)
    arr = np.stack([w for _, w in ws]).astype(np.float32)
    return arr[:, :ctx], arr[:, ctx:], np.array([i for i, _ in ws])


# ----------------------------------------------------------------------------- forecasters
def seasonal_naive(season: int, hor: int = 64, ctx: int | None = 256) -> Forecaster:
    """Repeat the last season.

    Median = seasonal naive.  The P10/P90 offsets are the empirical 0.1/0.9 quantiles of the
    in-context lag-``k*season`` differences, ``k = ceil(step / season)`` (the number of seasons
    the step reaches ahead), clipped so that P10 <= median <= P90.
    """

    def fn(x):
        n, t = x.shape
        h = np.arange(hor)
        k_of = h // season + 1
        med = x[:, t - season + (h % season)]
        q = np.empty((n, hor, 3), np.float32)
        q[..., 1] = med
        for k in np.unique(k_of):
            lag = int(k * season)
            if lag >= t:
                raise ValueError(f"context {t} too short for lag {lag}")
            d = x[:, lag:].astype(np.float64) - x[:, :-lag]
            lo, hi = np.quantile(d, [KNOTS[0], KNOTS[2]], axis=1)
            sel = k_of == k
            q[:, sel, 0] = med[:, sel] + np.minimum(lo, 0)[:, None]
            q[:, sel, 2] = med[:, sel] + np.maximum(hi, 0)[:, None]
        return q

    return _Fn(fn, ctx, hor, f"seasonal_naive_{season}")


def teacher_forecaster(ckpt, ctx: int | None = None, hor: int = 64, batch: int = 64) -> Forecaster:
    """Timestral-5M zero-shot (univariate graph); ``ctx`` defaults to 256, any multiple of 32."""
    from .. import teacher as tch

    ctx = ctx or 256
    p = 32
    assert ctx % p == 0 and hor % p == 0, "Timestral-5M needs multiples of its patch size (32)"
    model, spec = tch.load_teacher(ckpt, 1, ctx // p, hor // p)
    idx = _knot_index(spec.quantile_knots)

    def fn(x):
        q = tch.teacher_forecast(model, spec, x[:, None, :], batch=batch)     # (N, 1, H, Q_teacher)
        return q[:, 0][..., idx]

    return _Fn(fn, ctx, hor, f"timestral5m_ctx{ctx}")


def _load_student(run_dir, quantized: bool):
    from .. import student as stu

    run_dir = Path(run_dir)
    conf = json.loads((run_dir / "config.json").read_text())
    cfg = stu.StudentConfig.from_dict(conf.get("student", conf))
    model = stu.build_student(cfg, 1, cfg.preset if quantized else "float")
    model.load_weights(str(run_dir / ("qat.weights.h5" if quantized else "float.weights.h5")))
    return model, cfg


def student_forecaster(run_dir_or_model, quantized: bool = False, cfg=None, batch: int = 256) -> Forecaster:
    """Any ``timestral_kd`` student / foundation model, run univariate (V = 1).

    ``run_dir_or_model``: a run directory (``config.json`` + ``float.weights.h5`` /
    ``qat.weights.h5``; ``quantized`` picks the QAT weights and the config's preset) or a built
    keras model together with its ``cfg`` (:class:`StudentConfig` or dict).  Channel-independent
    students (``variate_every = 0``) trained on V variates load into the V = 1 graph unchanged.
    Preprocessing as in training (``teacher.student_frame`` / ``from_student_space``).
    """
    from .. import student as stu
    from .. import teacher as tch

    if isinstance(run_dir_or_model, (str, Path)):
        model, cfg = _load_student(run_dir_or_model, quantized)
        name = f"{Path(run_dir_or_model).name}_{'qat' if quantized else 'float'}"
    else:
        if cfg is None:
            raise ValueError("a keras model needs its cfg")
        model = run_dir_or_model
        cfg = cfg if isinstance(cfg, stu.StudentConfig) else stu.StudentConfig.from_dict(cfg)
        name = cfg.name
    idx = _knot_index(cfg.knots)

    def fn(x):
        xs, loc, sc = tch.student_frame(x[:, None, :], cfg.patch_size)
        z = model.predict(xs, batch_size=batch, verbose=0)
        return tch.from_student_space(z, loc, sc)[:, 0][..., idx]

    return _Fn(fn, cfg.ctx_steps, cfg.hor_steps, name)


def engine_forecaster(codec_npz, batch: int = 256) -> Forecaster:
    """The GateMate engine: instruction-level simulator of the deployed program (``board.Codec``),
    bit-exact with the hardware.  Same encoding/decoding as ``board.run_windows``, batched."""
    from .. import teacher as tch
    from ..board import Codec
    from ..hw.fullmodel import isa
    from ..hw.fullmodel import program as pg

    codec = Codec(codec_npz)
    cfg = codec.prog.cfg
    img = isa.compile_program(codec.prog)
    idx = _knot_index(cfg["knots"])
    hor = codec.h * codec.P

    def fn(x):
        out = []
        for i in range(0, len(x), batch):
            xs, loc, sc = tch.student_frame(x[i:i + batch, None, :], cfg["patch_size"])
            codes = pg.quantize_input(xs, codec.prog.hw)[:, 0]                  # (n, ctx) input words
            raw = isa.simulate(img, codes).reshape(len(codes), 1, hor, codec.Q)
            z = pg.quantiles_from_raw(raw, codec.prog).astype(np.float32)
            out.append(tch.from_student_space(z, loc, sc)[:, 0][..., idx])
        return np.concatenate(out)

    return _Fn(fn, int(cfg["ctx_steps"]), hor, f"engine_{cfg['name']}")


# ----------------------------------------------------------------------------- scoring
def _scale(x, season):
    return np.mean(np.abs(x[:, season:] - x[:, :-season]), axis=1)


def score(f: Forecaster, x: np.ndarray, y: np.ndarray, season: int, scale_ctx: int | None = 256,
          q: np.ndarray | None = None) -> dict:
    """``mase`` (mean over windows), ``wql``, ``coverage_80`` and ``n`` of forecaster ``f`` on ``(x, y)``.

    The MASE scale is the in-context seasonal-naive MAE over the last ``scale_ctx`` steps of ``x``
    (all steps if ``None``), so it does not depend on how much context the model uses.  Pass
    precomputed quantiles ``q`` to skip the forecast.
    """
    q = f(x) if q is None else q
    xc = x if scale_ctx is None else x[:, -scale_ctx:]
    ms = dd.mase(q[:, None, :, 1], y[:, None], xc[:, None], season)[:, 0]
    wq = dd.wql(q[:, None], y[:, None], KNOTS)[0]
    return {"mase": float(np.mean(ms)), "wql": float(wq), "coverage_80": dd.coverage(q, y, KNOTS), "n": int(len(y))}


def evaluate(forecasters: dict, datasets: dict, ctx: int | None = None, hor: int = 64, n_windows: int = 1,
             max_series: int | None = 500, seed: int = 0, scale_ctx: int = 256, only: dict | None = None,
             verbose: bool = True):
    """Score every forecaster on every dataset -> long DataFrame (one row per dataset x model).

    ``forecasters``: name -> forecaster; ``None`` means the seasonal naive with the dataset's
    season.  ``datasets``: name -> ``(series_list, season)``.  ``ctx``: window context (default:
    the longest ``ctx`` among the forecasters, at least ``scale_ctx``).  ``only``: name -> datasets
    a forecaster is restricted to (e.g. an in-domain model or the slower engine simulator).
    Columns: dataset, model, season, n, mase, wql, coverage_80, seconds, n_dropped_flat.
    """
    import pandas as pd

    need = [getattr(f, "ctx", None) for f in forecasters.values() if f is not None]
    ctx = ctx or max([scale_ctx] + [c for c in need if c])
    rows = []
    for dname, (series, season) in datasets.items():
        x, y, sid = windows(series, ctx, hor, n_windows=n_windows, max_series=max_series, seed=seed)
        ok = _scale(x[:, -scale_ctx:], season) > 0
        x, y = x[ok], y[ok]
        if verbose:
            print(f"[{dname}] season {season}: {len(x)} windows from {len(np.unique(sid))} of {len(series)} series "
                  f"({int((~ok).sum())} with zero seasonal scale dropped)", flush=True)
        for mname, f in forecasters.items():
            if only and mname in only and dname not in only[mname]:
                continue
            f = seasonal_naive(season, hor) if f is None else f
            t0 = time.time()
            r = score(f, x, y, season, scale_ctx)
            r.update(dataset=dname, model=mname, season=season, seconds=round(time.time() - t0, 2),
                     n_dropped_flat=int((~ok).sum()))
            rows.append(r)
            if verbose:
                print(f"   {mname:24s} MASE {r['mase']:.3f}  WQL {r['wql']:.3f}  cov80 {r['coverage_80']:.2f}"
                      f"  ({r['seconds']} s)", flush=True)
    cols = ["dataset", "model", "season", "n", "mase", "wql", "coverage_80", "seconds", "n_dropped_flat"]
    return pd.DataFrame(rows, columns=cols)


def aggregate(df, baseline: str = "seasonal_naive"):
    """Geometric mean over datasets of MASE and WQL relative to ``baseline`` (Chronos-style).

    Only datasets on which both the model and the baseline were scored count (``n_datasets``).
    """
    import pandas as pd

    base = df[df.model == baseline].set_index("dataset")
    rows = []
    for m, g in df.groupby("model", sort=False):
        g = g.set_index("dataset")
        common = g.index.intersection(base.index)
        rel = {k: g.loc[common, k] / base.loc[common, k] for k in ("mase", "wql")}
        rows.append({"model": m, "gmean_rel_mase": float(np.exp(np.mean(np.log(rel["mase"])))),
                     "gmean_rel_wql": float(np.exp(np.mean(np.log(rel["wql"])))),
                     "mean_coverage_80": float(g.loc[common, "coverage_80"].mean()), "n_datasets": len(common)})
    return pd.DataFrame(rows).sort_values("gmean_rel_mase").reset_index(drop=True)


def main(argv=None):
    """``python -m timestral_kd fm-eval RUN [RUN ...]``: zero-shot table + aggregate on the held-out datasets."""
    import argparse
    import os

    from .. import paths

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("runs", nargs="*", type=Path, help="student / foundation-model run directories")
    ap.add_argument("--qat", action="store_true", help="also score the quantised weights (qat.weights.h5)")
    ap.add_argument("--teacher", action="store_true", help="include Timestral-5M (contexts 256 and 512)")
    ap.add_argument("--engine", type=Path, nargs="*", default=[], help="codec.npz of deployed engines")
    ap.add_argument("--n-windows", type=int, default=5, help="rolling forecast windows per series (from the end)")
    ap.add_argument("--datasets", nargs="*", default=None, help="subset of the held-out datasets")
    ap.add_argument("--out", type=Path, default=None, help="CSV prefix (default runs/fm/zeroshot)")
    a = ap.parse_args(argv)
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    fc = {"seasonal_naive": None}
    if a.teacher:
        fc["timestral5m_ctx256"] = teacher_forecaster(paths.CKPT, ctx=256)
        fc["timestral5m_ctx512"] = teacher_forecaster(paths.CKPT, ctx=512)
    for r in a.runs:
        name = r.name
        if (r / "float.weights.h5").exists():
            fc[f"{name}_float"] = student_forecaster(r)
        if a.qat and (r / "qat.weights.h5").exists():
            fc[f"{name}_qat"] = student_forecaster(r, quantized=True)
    for c in a.engine:
        fc[f"engine_{c.parent.name}"] = engine_forecaster(c)
    data = load_held_out(a.datasets)
    df = evaluate(fc, data, n_windows=a.n_windows)
    agg = aggregate(df)
    out = a.out or paths.RUNS / "fm" / "zeroshot"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{out}.csv", index=False)
    agg.to_csv(f"{out}_aggregate.csv", index=False)
    print(agg.round(3).to_string(index=False))
    return df, agg


if __name__ == "__main__":
    main()
