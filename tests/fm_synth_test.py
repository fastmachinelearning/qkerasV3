"""Synthetic pre-training data for the Timestral foundation model (timestral_kd.fm.synth)."""
import itertools
import os
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples", "timestral"))

from timestral_kd.fm import synth  # noqa: E402

L = 320


@pytest.mark.parametrize("name", list(synth.FAMILIES))
def test_family_shape_dtype_finite(name):
    x = synth.FAMILIES[name](np.random.default_rng(0), 7, L)
    assert x.shape == (7, L) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert (x.std(1) > 0).any()


@pytest.mark.parametrize("name", list(synth.FAMILIES))
def test_family_zero_rows(name):
    assert synth.FAMILIES[name](np.random.default_rng(0), 0, L).shape == (0, L)


def test_generate_shape_dtype_finite():
    for length in (64, L, 1024):
        x = synth.generate(50, length, seed=3)
        assert x.shape == (50, length) and x.dtype == np.float32
        assert np.isfinite(x).all()


def test_generate_deterministic():
    a = synth.generate(64, L, seed=11)
    b = synth.generate(64, L, seed=11)
    c = synth.generate(64, L, seed=12)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_default_mix_uses_all_families():
    assert set(synth.DEFAULT_MIX) == set(synth.FAMILIES)
    assert abs(sum(synth.DEFAULT_MIX.values()) - 1.0) < 1e-9
    x, lab = synth.generate(400, L, seed=0, return_labels=True)
    assert len(lab) == len(x)
    counts = {k: int((lab == k).sum()) for k in synth.FAMILIES}
    assert all(c > 0 for c in counts.values()), counts
    for k, w in synth.DEFAULT_MIX.items():          # multinomial counts near the weights
        assert abs(counts[k] / 400 - w) < 0.08, (k, counts[k])


def test_custom_mix_and_errors():
    _, lab = synth.generate(30, L, seed=0, mix={"arma": 1.0, "regime": 0.0}, return_labels=True)
    assert set(lab) == {"arma"}
    with pytest.raises(KeyError):
        synth.generate(5, L, mix={"nope": 1.0})
    with pytest.raises(ValueError):
        synth.generate(5, L, mix={"arma": 0.0})


def test_scales_and_signs_vary():
    x = synth.generate(500, L, seed=5)
    mean, std = x.mean(1), x.std(1)
    assert (mean < 0).mean() > 0.05                 # negative series exist
    assert (x.min(1) > 0).mean() > 0.2              # strictly positive series exist
    s = std[std > 0]
    assert np.log10(s.max() / s.min()) > 3          # scales span several decades


def test_stream_reproducible_and_restartable():
    s1 = list(itertools.islice(synth.SynthStream(16, L, seed=4), 3))
    s2 = list(itertools.islice(synth.SynthStream(16, L, seed=4), 3))
    s3 = next(synth.SynthStream(16, L, seed=4, start=2))
    for a, b in zip(s1, s2):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(s1[2], s3)
    assert not np.array_equal(s1[0], s1[1])
    assert s1[0].shape == (16, L) and s1[0].dtype == np.float32


def test_statistics_helpers():
    t = np.arange(512)
    x = np.stack([np.sin(2 * np.pi * t / 24), np.random.default_rng(0).normal(size=512)])
    has, per = synth.dominant_period(x)
    assert has[0] and abs(per[0] - 24) < 1.0 and not has[1]
    r = synth.lag1_autocorr(x)
    assert r[0] > 0.9 and abs(r[1]) < 0.15


def test_throughput():
    t0 = time.perf_counter()
    synth.generate(512, L, seed=1)
    rate = 512 / (time.perf_counter() - t0)
    assert rate > 300, f"{rate:.0f} series/s"       # measured ~6700 series/s on an 11-core laptop
