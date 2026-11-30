"""Zero-shot evaluation harness (timestral_kd.fm.zeroshot) on toy series."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples", "timestral"))

from timestral_kd import data as dd  # noqa: E402
from timestral_kd.fm import zeroshot as zs  # noqa: E402

CKPT = Path(os.environ.get("TIMESTRAL_CKPT", Path(HERE).parent / "ts" / "Timestral-5M"))
CODEC = os.environ.get("TIMESTRAL_KD_CODEC")   # a deploy/<run>/codec.npz (optional)


def _sine(n=1000, period=24, level=10.0, amp=3.0, phase=0.0):
    return (level + amp * np.sin(2 * np.pi * np.arange(n) / period + phase)).astype(np.float32)


def _oracle(y):
    """Forecaster that returns the truth (for the windows of ``y`` in order)."""
    return lambda x: np.repeat(y[:, :, None], 3, axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------- windows
def test_windows_last_and_rolling():
    s = np.arange(1000, dtype=np.float32)
    x, y, sid = zs.windows([s], ctx=256, hor=64)
    assert x.shape == (1, 256) and y.shape == (1, 64) and sid.tolist() == [0]
    np.testing.assert_array_equal(y[0], s[-64:])
    np.testing.assert_array_equal(x[0], s[-320:-64])
    x, y, sid = zs.windows([s], ctx=256, hor=64, n_windows=3)
    assert len(x) == 3
    np.testing.assert_array_equal(y[-1], s[-64:])                  # chronological order
    np.testing.assert_array_equal(y[1], s[-128:-64])                # stride = hor
    np.testing.assert_array_equal(y[0], s[-192:-128])
    x, y, _ = zs.windows([s], ctx=256, hor=64, n_windows=2, stride=10)
    np.testing.assert_array_equal(y[0], s[-74:-10])


def test_windows_skip_nan_flat_and_short():
    s = np.arange(1000, dtype=np.float32)
    s[-10] = np.nan                                                  # last window is invalid -> walk back
    flat = np.ones(1000, np.float32)
    short = np.arange(300, dtype=np.float32)
    x, y, sid = zs.windows([s, flat, short], ctx=256, hor=64)
    assert sid.tolist() == [0] and np.isfinite(x).all() and np.isfinite(y).all()
    np.testing.assert_array_equal(y[0], s[-128:-64])


def test_windows_max_series_seeded():
    series = [np.arange(400, dtype=np.float32) + i for i in range(50)]
    a = zs.windows(series, 256, 64, max_series=10, seed=3)[2]
    b = zs.windows(series, 256, 64, max_series=10, seed=3)[2]
    c = zs.windows(series, 256, 64, max_series=10, seed=4)[2]
    assert len(a) == 10 and len(set(a.tolist())) == 10 and np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.all(np.diff(a) > 0)


# ----------------------------------------------------------------------------- seasonal naive / score
def test_seasonal_naive_sine_exact():
    series = [_sine(phase=p) for p in np.linspace(0, 3, 8)]
    x, y, _ = zs.windows(series, 256, 64)
    f = zs.seasonal_naive(24)
    q = f(x)
    assert q.shape == (8, 64, 3) and q.dtype == np.float32
    r = zs.score(f, x, y, 24)
    assert r["mase"] < 1e-4 and r["wql"] < 1e-5 and r["coverage_80"] == 1.0 and r["n"] == 8
    assert zs.score(zs.seasonal_naive(17), x, y, 24)["mase"] > 0.1      # wrong season


def test_seasonal_naive_band_and_coverage():
    rng = np.random.default_rng(0)
    series = [_sine(n=600, period=24) + rng.normal(0, 1, 600).astype(np.float32) for _ in range(300)]
    x, y, _ = zs.windows(series, 256, 64)
    q = zs.seasonal_naive(24)(x)
    assert np.all(q[..., 0] <= q[..., 1]) and np.all(q[..., 1] <= q[..., 2])
    # error y - median and the band both come from differences of two noise samples -> ~80 %
    cov = dd.coverage(q, y, zs.KNOTS)
    assert 0.74 < cov < 0.86
    # the band widens when the forecast reaches more seasons ahead (daily data, season 7)
    q7 = zs.seasonal_naive(7)(np.cumsum(rng.normal(0, 1, (200, 256)), axis=1).astype(np.float32))
    w = (q7[..., 2] - q7[..., 0]).mean(axis=0)
    assert w[-1] > 1.5 * w[0]


def test_score_matches_package_metrics():
    rng = np.random.default_rng(1)
    x = rng.normal(5, 1, (20, 300)).astype(np.float32)
    y = rng.normal(5, 1, (20, 64)).astype(np.float32)
    q = np.sort(rng.normal(5, 1, (20, 64, 3)), axis=-1).astype(np.float32)
    r = zs.score(lambda _: q, x, y, 24, scale_ctx=256)
    ref_mase = dd.mase(q[..., 1], y, x[:, -256:], 24).mean()
    assert r["mase"] == pytest.approx(float(ref_mase), rel=1e-6)
    assert r["wql"] == pytest.approx(float(dd.wql(q[:, None], y[:, None], zs.KNOTS)[0]), rel=1e-6)
    assert r["coverage_80"] == pytest.approx(float(np.mean((y >= q[..., 0]) & (y <= q[..., 2]))))
    o = zs.score(_oracle(y), x, y, 24)
    assert o["mase"] == 0 and o["wql"] == 0 and o["coverage_80"] == 1.0


def test_forecaster_crops_context():
    seen = {}

    def fn(x):
        seen["shape"] = x.shape
        return np.zeros((len(x), 64, 3), np.float32)

    f = zs._Fn(fn, 256, 64, "probe")
    f(np.zeros((3, 512), np.float32))
    assert seen["shape"] == (3, 256)
    with pytest.raises(ValueError):
        f(np.zeros((3, 100), np.float32))


# ----------------------------------------------------------------------------- evaluate / aggregate
def test_evaluate_and_aggregate():
    rng = np.random.default_rng(2)
    hourly = [_sine(800, 24, phase=p) + rng.normal(0, 0.3, 800).astype(np.float32) for p in range(6)]
    daily = [_sine(800, 7, phase=p) + rng.normal(0, 0.3, 800).astype(np.float32) for p in range(4)]
    data = {"hourly": (hourly, 24), "daily": (daily, 7)}

    def mean_fc(x):                                    # a deliberately poor model: context mean
        m = x[:, -256:].mean(axis=1)
        return np.repeat(np.stack([m - 1, m, m + 1], -1)[:, None], 64, axis=1).astype(np.float32)

    fc = {"seasonal_naive": None, "mean": zs._Fn(mean_fc, 256, 64, "mean"), "snaive_daily_only": None}
    df = zs.evaluate(fc, data, max_series=5, only={"snaive_daily_only": ["daily"]}, verbose=False)
    assert len(df) == 5 and set(df.columns) >= {"dataset", "model", "mase", "wql", "coverage_80", "n"}
    assert df.set_index(["dataset", "model"]).loc[("hourly", "seasonal_naive"), "n"] == 5
    agg = zs.aggregate(df).set_index("model")
    assert agg.loc["seasonal_naive", "gmean_rel_mase"] == pytest.approx(1.0)
    assert agg.loc["snaive_daily_only", "n_datasets"] == 1
    p = df.pivot(index="dataset", columns="model", values="mase")
    expect = np.exp(np.mean(np.log(p["mean"] / p["seasonal_naive"])))
    assert agg.loc["mean", "gmean_rel_mase"] == pytest.approx(expect) and expect > 1


def test_load_parquet_series(tmp_path):
    a = np.arange(10, dtype=float)
    a[3:5] = np.nan                                   # short gap -> interpolated
    b = np.arange(10, dtype=float) * 2
    b[2:8] = np.nan                                   # long gap -> stays NaN
    df = pd.DataFrame({"id": ["s0", "s1"], "timestamp": [np.arange(10), np.arange(10)],
                       "T1": [a, a + 1], "T2": [b, b]})
    df.to_parquet(tmp_path / "toy.parquet")
    s = zs.load_parquet_series(tmp_path / "toy.parquet", max_gap=3)
    assert len(s) == 4 and all(v.dtype == np.float32 for v in s)
    np.testing.assert_allclose(s[0], np.arange(10))
    assert np.isnan(s[1][2:8]).all()


# ----------------------------------------------------------------------------- models
def test_student_forecaster_from_model():
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    from timestral_kd import student as stu
    from timestral_kd import teacher as tch

    cfg = stu.StudentConfig(name="tiny", patch_size=16, d_model=8, num_heads=2, mlp_hidden=16, n_blocks=1,
                            variate_every=0, ctx_steps=64, hor_steps=32)       # 9 knots
    model = stu.build_student(cfg, 1, "float")
    f = zs.student_forecaster(model, cfg=cfg.to_dict())
    x = (_sine(400)[None, :] + np.arange(3)[:, None]).astype(np.float32)
    q = f(x)
    assert q.shape == (3, 32, 3) and f.ctx == 64
    xs, loc, sc = tch.student_frame(x[:, None, -64:], 16)
    full = tch.from_student_space(model.predict(xs, verbose=0), loc, sc)[:, 0]
    np.testing.assert_allclose(q, full[..., [0, 4, 8]], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not (CKPT / "model.safetensors").exists(), reason="Timestral-5M checkpoint not available")
def test_teacher_forecaster():
    f = zs.teacher_forecaster(CKPT, ctx=128, hor=64)
    x = np.stack([_sine(300, phase=p) for p in range(4)])
    q = f(x)
    assert q.shape == (4, 64, 3) and np.all(np.diff(q, axis=-1) >= -1e-4)
    rng = np.random.default_rng(0)
    xw, yw, _ = zs.windows([_sine(1000, phase=p) + rng.normal(0, 0.3, 1000).astype(np.float32)
                            for p in range(8)], 128, 64)
    # on a noisy sine the teacher is about as good as the (here optimal) seasonal naive
    assert zs.score(f, xw, yw, 24)["mase"] < 1.5 * zs.score(zs.seasonal_naive(24, ctx=128), xw, yw, 24)["mase"]


@pytest.mark.skipif(not CODEC or not Path(CODEC).exists(), reason="set TIMESTRAL_KD_CODEC to a deploy codec.npz")
def test_engine_forecaster_matches_board_simulator():
    from timestral_kd import board

    f = zs.engine_forecaster(CODEC)
    rng = np.random.default_rng(0)
    x = np.stack([_sine(f.ctx, phase=p) + rng.normal(0, 0.2, f.ctx).astype(np.float32) for p in range(6)])
    ref = board.run_windows(board.Codec(CODEC), x[:, None])["pred"][:, 0]
    knots = [round(k, 6) for k in board.Codec(CODEC).prog.cfg["knots"]]
    np.testing.assert_allclose(f(x), ref[..., [knots.index(k) for k in zs.KNOTS]], rtol=1e-4, atol=1e-4)
