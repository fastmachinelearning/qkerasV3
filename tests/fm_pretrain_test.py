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
    assert met["V"] == 1 and met["preset"] == "B3W6" and met["hw"] == pt.FM_HW
    for f in ("float.weights.h5", "qat.weights.h5", "history.json"):
        assert (out / f).exists()

    # deploy picks the pinned input width up from metrics.json; --in-bits overrides it
    from timestral_kd import deploy
    from timestral_kd.hw.fullmodel import program as pg

    s = deploy.build(str(out), tmp_path / "dep", n_selftest=1)
    assert s["in_bits"] == pt.FM_HW["in_bits"] == pg.Program.load(str(tmp_path / "dep" / "codec.npz")).hw["in_bits"]
    assert "4 hex digits each" in (tmp_path / "dep" / "README.md").read_text()
    assert json.loads((tmp_path / "dep" / "nn.json").read_text())["mem"]["in_word_bits"] == 16
    s12 = deploy.main([str(out), "--out", str(tmp_path / "dep12"), "--selftest", "1", "--in-bits", "12"])
    assert s12["in_bits"] == 12 and "3 hex digits each" in (tmp_path / "dep12" / "README.md").read_text()
    with pytest.raises(ValueError, match="int16_t"):
        deploy.build(str(out), tmp_path / "dep20", n_selftest=1, hw=pg.HWFormats(in_bits=20))


def test_ram16_deploy_matches_reference_and_fits(tmp_path):
    """16-bit engine RAM: calibrated formats, program.forward == ISA simulator, every stored value in range,
    32-bit deploys unchanged."""
    from timestral_kd import deploy
    from timestral_kd import teacher as tch
    from timestral_kd.fm import synth
    from timestral_kd.hw.fullmodel import isa
    from timestral_kd.hw.fullmodel import program as pg

    out = tmp_path / "fm"
    pt.pretrain(out, {"synth": 1}, "float", epochs=1, steps=2, batch=8, verbose=0, range_clip=True)
    pt.pretrain(out, {"synth": 1}, "qat", epochs=1, steps=2, batch=8, verbose=0, preset="B3W6A11")
    s = deploy.build(str(out), tmp_path / "dep", n_selftest=1, hw=pg.HWFormats(in_bits=16, ram_bits=16),
                     soc=dict(main_ram_size=16384, integrated_sram_size=4096))
    assert s["ram_bits"] == 16 and s["ram_formats"]["store_f"]
    nn = json.loads((tmp_path / "dep" / "nn.json").read_text())
    assert nn["soc"] == {"cpu_variant": "minimal", "main_ram_size": 16384, "integrated_sram_size": 4096}
    assert "reg [15:0] ram" in (tmp_path / "dep" / "rtl" / "engine.v").read_text()
    prog = pg.Program.load(str(tmp_path / "dep" / "codec.npz"))
    assert prog.hw["ram_bits"] == 16
    x = synth.generate(64, prog.cfg["ctx_steps"], seed=123)
    xs, _, _ = tch.student_frame(x[:, None, :], prog.cfg["patch_size"])
    r = isa.check(prog, pg.quantize_input(xs, prog.hw))
    assert r["mismatches"] == 0 and r["ram_width"] <= 16
    p32 = deploy.build(str(out), tmp_path / "dep32", n_selftest=1, hw=pg.HWFormats(in_bits=16))
    assert p32["ram_bits"] == 32 and "ram_formats" not in p32
    assert "reg [31:0] ram" in (tmp_path / "dep32" / "rtl" / "engine.v").read_text()
