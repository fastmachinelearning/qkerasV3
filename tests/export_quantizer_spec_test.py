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
"""Tests for the quantizer -> QuantSpec mapping used by qkeras.export."""

import keras
import numpy as np
import pytest

from qkeras import quantized_bits, quantized_relu
from qkeras.export._quant import (
    activation_spec,
    bake,
    qkeras_quantized_bits_np,
    qkeras_quantized_relu_np,
    weight_spec,
)


def _q(q, x):
    return np.asarray(keras.ops.convert_to_numpy(q(keras.ops.convert_to_tensor(x))))


@pytest.mark.parametrize(
    "bits,integer,sym,neg",
    [(8, 0, 0, True), (4, 1, 1, True), (6, 2, 0, False), (3, 0, 1, True)],
)
def test_quantized_bits_spec(bits, integer, sym, neg):
    q = quantized_bits(bits, integer, sym, keep_negative=neg, alpha=1)
    step = 2.0**integer / 2.0 ** (bits - int(neg))
    k = np.arange(-300, 300)
    x = np.concatenate([(k + 0.5) * step, (k + 0.49) * step, (k - 0.51) * step])
    x = x[np.abs(x) < 2.0**integer].astype(np.float32)
    ref = _q(q, x)
    np.testing.assert_array_equal(
        ref, qkeras_quantized_bits_np(x, bits, integer, sym, neg)
    )
    np.testing.assert_array_equal(ref, activation_spec(q).apply(x))


@pytest.mark.parametrize("bits,integer", [(8, 0), (4, 2), (6, 3)])
def test_quantized_relu_spec(bits, integer):
    q = quantized_relu(bits, integer)
    step = 2.0**integer / 2.0**bits
    k = np.arange(-50, 2**bits + 20)
    x = np.concatenate([(k + 0.5) * step, k * step]).astype(np.float32)
    ref = _q(q, x)
    np.testing.assert_array_equal(ref, qkeras_quantized_relu_np(x, bits, integer))
    np.testing.assert_array_equal(ref, activation_spec(q).apply(x))


def test_round_half_to_even():
    x = np.array([0.5, 1.5, 2.5, -0.5, -1.5], np.float32) / 128
    np.testing.assert_array_equal(
        _q(quantized_bits(8, 0, alpha=1), x) * 128, [0, 2, 2, -0, -2]
    )


def test_auto_po2_weight_spec_is_idempotent():
    w = np.random.default_rng(0).normal(0, 0.1, (3, 3, 8, 16)).astype(np.float32)
    q = quantized_bits(4, 0, 1, alpha="auto_po2")
    wq = bake(q, w)
    spec = weight_spec(q, w, wq)
    assert spec.is_po2 and spec.narrow and spec.bits == 4
    np.testing.assert_array_equal(spec.apply(wq), wq)
