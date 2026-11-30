"""Foundation-model pre-training (timestral_kd.fm.pretrain): window sampling, range-matched float
model, wider-weight presets, deployable run directories."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples", "timestral"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

from timestral_kd import student as stu  # noqa: E402
from timestral_kd.fm import pretrain as pt  # noqa: E402

from qkeras.distill import presets as P  # noqa: E402


def _cfg(**kw):
    return stu.StudentConfig.from_dict({**pt.default_config()["student"], **kw})


@pytest.mark.parametrize("name,bits", [("B3W4", 4), ("B3W6", 6)])
def test_wide_weight_presets_only_change_weights(name, bits):
    diff = {k for k in P.PRESETS["B3"] if P.PRESETS["B3"][k] != P.PRESETS[name][k]}
    assert diff == {"w"}
    assert P.bits_int(P.PRESETS[name]["w"])[0] == bits and P.is_quantized(name)


def test_valid_starts_skip_nan_and_flat_context():
    s = np.sin(np.arange(200) / 3.0).astype(np.float32)
    s[50] = np.nan
    s[120:170] = 1.0                                   # flat stretch
    st = pt.valid_starts(s, length=40, ctx=30)
    assert len(st) and st.max() <= len(s) - 40
    for t in st:
        w = s[t:t + 40]
        assert np.isfinite(w).all() and w[:30].std() > 0
    assert not any(t <= 50 < t + 40 for t in st)       # no window touches the NaN
    assert not any(120 <= t and t + 30 <= 170 for t in st)   # no context inside the flat stretch


def test_range_clip_float_model():
    cfg = _cfg()
    m0 = stu.build_student(cfg, 1, "float")
    m1 = stu.build_student(_cfg(range_clip=True), 1, "float")
    clips = [layer for layer in m1.layers if type(layer).__name__ == "Clip"]
    assert {c.name for c in clips} == {"embed_post", "b0_attn0_post", "b0_mlp_post", "head_post"}
    assert all(c.limit == stu.post_clip_limit("B3") == 8.0 for c in clips)
    assert m0.count_params() == m1.count_params()
    m1.set_weights(m0.get_weights())                   # same weights, only saturation differs
    x = np.random.default_rng(0).normal(size=(4, 1, cfg.ctx_steps)).astype(np.float32) * 0.1
    np.testing.assert_allclose(m0.predict(x, verbose=0), m1.predict(x, verbose=0), rtol=1e-5, atol=1e-5)


def test_pretrain_float_then_qat_writes_deployable_run(tmp_path):
    out = tmp_path / "fm"
    h = pt.pretrain(out, {"synth": 1}, "float", epochs=1, steps=2, batch=8, verbose=0, range_clip=True)
    assert np.isfinite(h["val_gt_pinball"]).all()
    pt.pretrain(out, {"synth": 1}, "qat", epochs=1, steps=2, batch=8, verbose=0, preset="B3W6")
    conf = json.loads((out / "config.json").read_text())
    assert conf["student"]["preset"] == "B3W6" and conf["student"]["range_clip"]
    assert set(conf["pretrain"]) == {"float", "qat"}
    met = json.loads((out / "metrics.json").read_text())
    assert met["V"] == 1 and met["preset"] == "B3W6"
    for f in ("float.weights.h5", "qat.weights.h5", "history.json"):
        assert (out / f).exists()
