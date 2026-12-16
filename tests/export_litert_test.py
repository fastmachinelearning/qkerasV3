# Copyright 2026 QKerasV3 contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for qkeras.export.to_litert (TensorFlow backend only)."""

import keras
import numpy as np
import pytest

if keras.backend.backend() != "tensorflow":
    pytest.skip("LiteRT export needs the TensorFlow backend", allow_module_level=True)
pytest.importorskip("tensorflow")

from conftest import half_grid_inputs  # noqa: E402

from qkeras import QActivation, QDense, quantized_bits, zoo  # noqa: E402
from qkeras.export import compare_litert, keras_reference, to_litert  # noqa: E402
from qkeras.export._quant import activation_spec  # noqa: E402
from qkeras.export.litert import litert_ops  # noqa: E402
from qkeras.export.testing import random_inputs, randomize_bn  # noqa: E402


def _assert_exact(model, tfl, x, skip=(), resolvers=("auto", "ref")):
    ref = keras_reference(model, x)
    for r in resolvers:
        cmp = compare_litert(model, tfl, x, resolver=r, ref=ref)
        for i, b in enumerate(cmp.bit_exact):
            if i not in skip:
                assert b == 1.0, str(cmp)


def test_kitchen_sink_bit_exact(kitchen_sink):
    x = random_inputs(kitchen_sink, 128, scale=0.7)
    tfl = to_litert(kitchen_sink)
    _assert_exact(kitchen_sink, tfl, x, skip=(1,))
    assert compare_litert(kitchen_sink, tfl, x).max_ulp[1] <= 8


def test_rounding_ties_bit_exact(kitchen_sink):
    x = half_grid_inputs((16, 16, 3), 2.0**-7, n=64)
    _assert_exact(kitchen_sink, to_litert(kitchen_sink), x, skip=(1,))


def test_conv1d_causal_bit_exact(conv1d_model):
    x = random_inputs(conv1d_model, 128, scale=1.5)
    _assert_exact(conv1d_model, to_litert(conv1d_model), x)


def test_clipping_reproduces_qkeras_straight_through_form():
    """For huge |x| QKeras returns x + (xq - x), which is not always the clean
    clipped value in float32. LiteRT must reproduce it exactly."""
    keras.utils.set_random_seed(0)
    inp = keras.Input((64,))
    q = QActivation(quantized_bits(8, 0, alpha=1))
    x = q(inp)
    out = QDense(4, kernel_quantizer=quantized_bits(8, 0, alpha=1), use_bias=False)(x)
    m = keras.Model(inp, [x, out])
    xs = (np.random.default_rng(0).normal(0, 1, (256, 64)) * 3e5).astype(np.float32)
    ref = keras_reference(m, xs)
    assert compare_litert(m, to_litert(m), xs, ref=ref).exact
    clean = activation_spec(q.activation).apply(xs)
    assert np.mean(clean != ref[0]) > 0


@pytest.mark.parametrize(
    "name",
    [
        "kws_ds_cnn",
        "ic_resnet8",
        "ad_autoencoder",
        "har_cnn1d",
        "digits_cnn",
        "vww_mobilenet_v1",
    ],
)
def test_zoo_bit_exact(name):
    keras.utils.set_random_seed(1)
    m = randomize_bn(zoo.get(name, w_bits=6, a_bits=6))
    _assert_exact(m, to_litert(m), random_inputs(m, 48), resolvers=("auto",))


def test_builtin_ops_only(kitchen_sink):
    ops = litert_ops(to_litert(kitchen_sink))
    assert "ROUND" in ops
    assert not any(o.startswith("FLEX") or o == "CUSTOM" for o in ops)


def test_int8_mode_runs():
    keras.utils.set_random_seed(2)
    m = randomize_bn(zoo.get("digits_cnn"))
    x = random_inputs(m, 64, scale=0.5)
    tfl = to_litert(m, mode="int8", representative_data=[x[i] for i in range(32)])
    assert "ROUND" not in litert_ops(tfl)
    ref = keras_reference(m, x)[0]
    cmp = compare_litert(m, tfl, x, ref=[ref])
    assert cmp.max_abs[0] < 0.5 * np.abs(ref).max() + 1e-6
