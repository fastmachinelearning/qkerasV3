"""Own sensor data in the Timestral example: CSV loading, bundles from arrays, fine-tuning (--init)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples", "timestral"))
sys.path.insert(0, HERE)

from timestral_distill_test import _toy_bundle  # noqa: E402
from timestral_kd import data as dd  # noqa: E402


def _sensor_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-01-01", periods=n, freq="10min")
    temp = 21 + np.sin(np.arange(n) * 2 * np.pi / 144) + 0.1 * rng.normal(size=n)
    hum = 45 + 3 * np.cos(np.arange(n) * 2 * np.pi / 144)
    return pd.DataFrame({"time": t.strftime("%Y-%m-%d %H:%M:%S"), "temp_C": temp, "rh_pct": hum,
                         "status": ["ok"] * n})


def test_load_sensor_csv_comma_and_semicolon(tmp_path):
    df = _sensor_frame()
    df.loc[[10, 11], "temp_C"] = np.nan                    # short gap -> interpolated
    df.loc[200:260, "temp_C"] = np.nan                     # long dropout -> stays NaN
    df.to_csv(tmp_path / "a.csv", index=False)
    s, names = dd.load_sensor_csv(tmp_path / "a.csv")
    assert names == ["temp_C", "rh_pct"] and s.shape == (2, 400) and s.dtype == np.float32
    assert np.isfinite(s[0, 10:12]).all() and np.isnan(s[0, 210:250]).all()
    df.to_csv(tmp_path / "b.csv", index=False, sep=";", decimal=",")
    s2, names2 = dd.load_sensor_csv(tmp_path / "b.csv", columns=["rh_pct"])
    assert names2 == ["rh_pct"]
    np.testing.assert_allclose(s2[0], s[1], rtol=1e-6)


def test_load_sensor_csv_resamples_irregular_logs(tmp_path):
    df = _sensor_frame()
    df = df.drop(index=np.arange(0, 400, 7)).sample(frac=1, random_state=0)      # missing rows, shuffled
    df.to_csv(tmp_path / "c.csv", index=False)
    s, _ = dd.load_sensor_csv(tmp_path / "c.csv", freq="30min")
    t = pd.to_datetime(df["time"])
    n_bins = int((t.max().floor("30min") - t.min().floor("30min")) / pd.Timedelta("30min")) + 1
    assert s.shape == (2, n_bins) and np.isfinite(s).all()
    with pytest.raises(ValueError):
        dd.load_sensor_csv(tmp_path / "c.csv", freq="30min", time_col="nope")


def test_finetune_with_init(tmp_path, monkeypatch):
    from timestral_kd import __main__ as cli
    from timestral_kd import paths
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    _toy_bundle(tmp_path / "data")
    _toy_bundle(tmp_path / "data", name="toy2")
    cfg = {"student": {"name": "tiny", "d_model": 8, "num_heads": 2, "mlp_hidden": 8, "n_blocks": 1,
                       "variate_every": 0, "embed_hidden": 8, "head_hidden": 8, "ctx_steps": 64, "hor_steps": 32,
                       "preset": "B3", "deployment": "B", "act_fn": "relu", "gate_fn": "hard_sigmoid",
                       "knots": [0.1, 0.5, 0.9]},
           "train": {"float_epochs": 1, "qat_epochs": 1, "batch_size": 32, "verbose": 0}}
    (tmp_path / "tiny.json").write_text(json.dumps(cfg))
    cli.main(["train", str(tmp_path / "tiny.json"), "--dataset", "toy"])
    cli.main(["train", "--dataset", "toy2", "--init", "toy/tiny"])            # architecture from the init run
    m = json.loads((tmp_path / "students" / "toy2" / "tiny" / "metrics.json").read_text())
    c = json.loads((tmp_path / "students" / "toy2" / "tiny" / "config.json").read_text())
    assert m["init_from"].endswith("toy/tiny/float.weights.h5") and c["init"] == m["init_from"]
    assert np.isfinite(m["init"]["mase"]) and np.isfinite(m["qat"]["mase"])
    with pytest.raises(SystemExit):
        cli.main(["train", "--dataset", "toy2"])                              # neither config nor --init


def test_norm_eps_is_shared_by_float_and_quantised_student():
    from timestral_kd import student as stu
    cfg = stu.StudentConfig(name="t", d_model=8, num_heads=2, mlp_hidden=8, n_blocks=1, variate_every=0,
                            embed_hidden=8, head_hidden=8, ctx_steps=64, hor_steps=32, preset="B3",
                            act_fn="relu", gate_fn="hard_sigmoid", knots=(0.1, 0.5, 0.9))

    def eps(model):
        return sorted({round(float(layer.epsilon), 8) for layer in model.layers if hasattr(layer, "epsilon")
                       and "norm" in layer.name})

    assert eps(stu.build_student(cfg, 2, "B3")) == [1e-4]                 # default: QAT bound only
    cfg.norm_eps = 0.0625
    assert eps(stu.build_student(cfg, 2, "float")) == eps(stu.build_student(cfg, 2, "B3")) == [0.0625]


def test_compare_layers(tmp_path, monkeypatch):
    from timestral_kd import __main__ as cli
    from timestral_kd import diagnose, paths
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    _toy_bundle(tmp_path / "data")
    cfg = {"student": {"name": "tiny", "d_model": 8, "num_heads": 2, "mlp_hidden": 8, "n_blocks": 1,
                       "variate_every": 0, "embed_hidden": 8, "head_hidden": 8, "ctx_steps": 64, "hor_steps": 32,
                       "preset": "B3", "act_fn": "relu", "gate_fn": "hard_sigmoid", "knots": [0.1, 0.5, 0.9]},
           "train": {"float_epochs": 1, "qat_epochs": 0, "batch_size": 32, "verbose": 0}}
    (tmp_path / "tiny.json").write_text(json.dumps(cfg))
    cli.main(["train", str(tmp_path / "tiny.json"), "--dataset", "toy", "--norm-eps", "0.0625"])
    run = tmp_path / "students" / "toy" / "tiny"
    assert json.loads((run / "config.json").read_text())["student"]["norm_eps"] == 0.0625
    df = diagnose.compare_layers(run, tmp_path / "data" / "toy.npz", n_windows=16)
    assert {"rel_error", "float_max", "quant_max", "max_ratio"} <= set(df.columns) and len(df) > 10
    assert df.loc["patch_in", "rel_error"] < 1e-6
