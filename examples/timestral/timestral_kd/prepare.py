"""Build dataset bundles (windows + teacher soft labels + teacher scores).

Usually run as ``python -m timestral_kd data <dataset>``; directly::

    python -m timestral_kd.prepare --dataset kdd          # downloads the KDD parquet on first use
    python -m timestral_kd.prepare --dataset synthetic
    python -m timestral_kd.prepare --dataset csv --csv room.csv --name room --freq 10min --season 144

From Python (any sensor data)::

    from timestral_kd import data, prepare
    series, names = data.load_sensor_csv("room.csv", freq="10min")       # (V, T) + column names
    prepare.make_bundle([series], names, "room", season=144)            # -> runs/data/room.npz

A bundle ``<out>/<dataset>.npz`` holds ``{split}_x`` (N, V, teacher_ctx), ``{split}_y`` (N, V, H)
and ``{split}_tq`` (N, V, H, Qs) teacher quantiles (raw space) for split in train/val/test.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import data as dd
from . import paths
from . import teacher as tch

DATASETS = {
    # name: (season, default stride train/eval, variate names)
    "synthetic": (1, 48, None),
    "kdd": (24, 8, list(dd.KDD_DEFAULT)),
    "csv": (1, 16, None),             # season: --season (steps per day for daily cycles)
}


def build_series(args):
    if args.dataset == "synthetic":
        s = dd.synthetic_process(args.n_series, args.length, n_drivers=2, n_targets=3, seed=args.seed)
        return s, ["driver0", "driver1", "target0", "target1", "target2"]
    if args.dataset == "kdd":
        return dd.load_kdd_multivariate(args.kdd_parquet), list(dd.KDD_DEFAULT)
    s, names = dd.load_sensor_csv(args.csv, args.columns, time_col=args.time_col, freq=args.freq, sep=args.sep,
                                  max_gap=args.max_gap)
    return [s], names


def make_bundle(series: list[np.ndarray], names: list[str], name: str, season: int = 1, out: Path | None = None,
                teacher_ctx: int = 512, horizon: int = 64, stride: int = 16, max_train: int = 8000,
                fractions=(0.7, 0.1, 0.2), ckpt: Path | None = None, seed: int = 0, batch: int = 64,
                verbose: bool = True) -> Path:
    """Windows + Timestral teacher labels for any multivariate series -> ``<out>/<name>.npz``.

    ``series``: list of ``(V, T)`` arrays (one per recording; NaN marks dropouts), all with the same
    ``V`` variates ``names``.  Each series is split in time (train | val | test = ``fractions``);
    windows have ``teacher_ctx`` context + ``horizon`` steps, ``stride`` steps apart (2x for val/test).
    ``season``: steps per seasonal period (e.g. 24 for hourly data with daily cycles, 144 for
    10-minute data); used by MASE and the seasonal-naive baseline.  Teacher labels are cached.
    Returns the bundle path; ``<name>_info.json`` holds the teacher and seasonal-naive test scores.
    """
    out = Path(out) if out is not None else paths.data_dir()
    ckpt = ckpt or paths.CKPT
    parts = dd.chronological_split(series, fractions)
    bundle, info = {}, {"dataset": name, "variates": list(names), "season": int(season), "teacher_ctx": teacher_ctx,
                        "horizon": horizon, "knots": list(tch.DEFAULT_STUDENT_KNOTS)}
    for split, p, st, cap in [("train", parts[0], stride, max_train), ("val", parts[1], stride, 2000),
                              ("test", parts[2], 2 * stride, 4000)]:
        w = dd.make_windows(p, teacher_ctx, horizon, st, max_windows=cap, seed=seed)
        if len(w) == 0:
            raise ValueError(f"{split} split has no NaN-free window of {teacher_ctx} + {horizon} steps; "
                             "use longer recordings or a smaller teacher_ctx / horizon")
        t0 = time.time()
        tq = tch.cached_teacher_labels(out / "cache", {"dataset": name, "split": split, "seed": seed},
                                       ckpt, w.x, horizon, batch=batch)
        info[f"{split}_windows"] = len(w)
        info[f"{split}_teacher_seconds"] = round(time.time() - t0, 1)
        bundle.update({f"{split}_x": w.x, f"{split}_y": w.y, f"{split}_tq": tq.astype(np.float16)})
        if verbose:
            print(f"{split}: {len(w)} windows, teacher {info[f'{split}_teacher_seconds']} s", flush=True)

    x, y, q = bundle["test_x"], bundle["test_y"], bundle["test_tq"].astype(np.float32)
    knots = tch.DEFAULT_STUDENT_KNOTS
    info["teacher_test"] = dd.summarize(q, y, x, knots, season, names)
    sn = dd.seasonal_naive(x, horizon, season)
    info["seasonal_naive_test_mase"] = float(np.mean(dd.mase(sn, y, x, season)))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **bundle)
    (out / f"{name}_info.json").write_text(json.dumps(info, indent=1))
    if verbose:
        print(json.dumps({k: info[k] for k in ("teacher_test", "seasonal_naive_test_mase")}, indent=1))
    return out / f"{name}.npz"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: runs/data")
    ap.add_argument("--ckpt", type=Path, default=None, help="default: <repo>/ts/Timestral-5M or $TIMESTRAL_CKPT")
    ap.add_argument("--kdd-parquet", type=Path, default=None, help="default: downloaded to runs/data/raw")
    ap.add_argument("--csv", type=Path, default=None, help="sensor log (any separator; see data.load_sensor_csv)")
    ap.add_argument("--name", default=None, help="bundle name (default: the dataset name)")
    ap.add_argument("--columns", nargs="*", default=None, help="csv: sensor columns (default: all numeric)")
    ap.add_argument("--time-col", default=None, help="csv: timestamp column (default: detected)")
    ap.add_argument("--freq", default=None, help="csv: resample step, e.g. 10min or 1h")
    ap.add_argument("--sep", default=None, help="csv: separator (default: detected)")
    ap.add_argument("--max-gap", type=int, default=6, help="csv: longest gap (steps) that is interpolated")
    ap.add_argument("--season", type=int, default=None, help="steps per seasonal period (csv default 1)")
    ap.add_argument("--teacher-ctx", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--stride", type=int, default=None, help="train stride (eval uses 2x)")
    ap.add_argument("--max-train", type=int, default=8000)
    ap.add_argument("--n-series", type=int, default=80)
    ap.add_argument("--length", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args(argv)
    if args.dataset == "kdd" and args.kdd_parquet is None:
        args.kdd_parquet = paths.kdd_parquet()
    if args.dataset == "csv" and args.csv is None:
        ap.error("--csv is required for --dataset csv")
    season, stride, _ = DATASETS[args.dataset]
    series, names = build_series(args)
    make_bundle(series, names, args.name or args.dataset, season=args.season or season, out=args.out,
                teacher_ctx=args.teacher_ctx, horizon=args.horizon, stride=args.stride or stride,
                max_train=args.max_train, ckpt=args.ckpt, seed=args.seed, batch=args.batch)


if __name__ == "__main__":
    main()
