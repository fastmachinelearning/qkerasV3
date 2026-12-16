"""QGRU / QLSTM: all `implementation` and `reset_after` variants agree.

implementation=1 and implementation=2 are two ways of computing the same cell,
so with identical weights they must give identical outputs.
"""

import keras
import numpy as np
import pytest
from numpy.testing import assert_allclose

from qkeras import QGRU, QLSTM


def _np(x):
    """Tensor/variable -> numpy on every backend (np.array() fails on torch
    tensors that require grad)."""
    return keras.ops.convert_to_numpy(x)


QUANT = dict(
    kernel_quantizer="quantized_bits(4,0,1)",
    recurrent_quantizer="quantized_bits(4,0,1)",
    bias_quantizer="quantized_bits(4,0,1)",
    state_quantizer="quantized_bits(4,0,1)",
)


def _run(layer, x, weights=None):
    inputs = keras.layers.Input(x.shape[1:])
    model = keras.Model(inputs, layer(inputs))
    if weights is not None:
        layer.set_weights(weights)
    return _np(model(x)), layer.get_weights()


@pytest.mark.parametrize("reset_after", [False, True])
@pytest.mark.parametrize("return_sequences", [False, True])
def test_qgru_implementations_agree(reset_after, return_sequences):
    x = np.random.default_rng(0).uniform(-1, 1, size=(3, 5, 4)).astype("float32")
    kw = dict(units=6, reset_after=reset_after, return_sequences=return_sequences)

    y1, weights = _run(QGRU(implementation=1, **kw, **QUANT), x)
    y2, _ = _run(QGRU(implementation=2, **kw, **QUANT), x, weights)

    assert y1.shape == ((3, 5, 6) if return_sequences else (3, 6))
    assert_allclose(y2, y1, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("return_sequences", [False, True])
def test_qlstm_implementations_agree(return_sequences):
    x = np.random.default_rng(1).uniform(-1, 1, size=(3, 5, 4)).astype("float32")
    kw = dict(units=6, return_sequences=return_sequences)

    y1, weights = _run(QLSTM(implementation=1, **kw, **QUANT), x)
    y2, _ = _run(QLSTM(implementation=2, **kw, **QUANT), x, weights)
    assert_allclose(y2, y1, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("reset_after", [False, True])
def test_unquantized_qgru_matches_keras_gru(reset_after):
    """Without quantizers, QGRU is a plain Keras GRU."""
    x = np.random.default_rng(2).uniform(-1, 1, size=(3, 5, 4)).astype("float32")
    kw = dict(units=6, reset_after=reset_after, recurrent_activation="sigmoid")

    y_ref, weights = _run(keras.layers.GRU(implementation=2, **kw), x)
    for impl in (1, 2):
        y_q, _ = _run(QGRU(implementation=impl, activation="tanh", **kw), x, weights)
        assert_allclose(y_q, y_ref, rtol=1e-5, atol=1e-6)
