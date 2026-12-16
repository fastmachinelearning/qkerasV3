"""Serialization tests for the batchnorm-folded layers.

QDenseBatchnorm, QConv2DBatchnorm and QDepthwiseConv2DBatchnorm must survive
get_config()/from_config() and a .keras save/load with identical outputs.
"""

import os

import keras
import numpy as np
import pytest
from keras import layers
from numpy.testing import assert_allclose

from qkeras import QConv2DBatchnorm, QDenseBatchnorm, QDepthwiseConv2DBatchnorm


def _np(x):
    """Tensor/variable -> numpy on every backend (np.array() fails on torch
    tensors that require grad)."""
    return keras.ops.convert_to_numpy(x)


CASES = [
    pytest.param(
        QDenseBatchnorm,
        (6,),
        dict(units=4, kernel_quantizer="quantized_bits(4,0,1)"),
        id="QDenseBatchnorm",
    ),
    pytest.param(
        QConv2DBatchnorm,
        (8, 8, 3),
        dict(filters=4, kernel_size=3, kernel_quantizer="quantized_bits(4,0,1)"),
        id="QConv2DBatchnorm",
    ),
    pytest.param(
        QDepthwiseConv2DBatchnorm,
        (8, 8, 3),
        dict(kernel_size=3, depthwise_quantizer="quantized_bits(4,0,1)"),
        id="QDepthwiseConv2DBatchnorm",
    ),
]


def _trained_model(cls, shape, kwargs):
    inputs = layers.Input(shape)
    outputs = cls(name="fused", bias_quantizer="quantized_bits(8,3,1)", **kwargs)(
        inputs
    )
    model = keras.Model(inputs, outputs)
    model.compile(optimizer="sgd", loss="mse")
    x = np.random.default_rng(0).normal(size=(16, *shape)).astype("float32")
    y = model.predict(x, verbose=0)
    # a couple of steps so BN statistics and the iteration counter move
    model.fit(x, y + 0.1, epochs=2, batch_size=8, verbose=0)
    return model, x


@pytest.mark.parametrize("cls,shape,kwargs", CASES)
def test_config_round_trip(cls, shape, kwargs):
    model, _ = _trained_model(cls, shape, kwargs)
    layer = model.get_layer("fused")
    clone = cls.from_config(layer.get_config())
    assert clone.get_config()["folding_mode"] == layer.get_config()["folding_mode"]


@pytest.mark.parametrize("cls,shape,kwargs", CASES)
def test_save_load_keras_format(cls, shape, kwargs, tmp_path):
    model, x = _trained_model(cls, shape, kwargs)
    path = os.path.join(tmp_path, "model.keras")
    model.save(path)
    loaded = keras.models.load_model(path)

    assert_allclose(
        loaded.predict(x, verbose=0), model.predict(x, verbose=0), rtol=1e-6
    )
    before = model.get_layer("fused")
    after = loaded.get_layer("fused")
    assert int(_np(after._iteration)) == int(_np(before._iteration)) > 0
    for w_before, w_after in zip(
        before.get_folded_weights(), after.get_folded_weights()
    ):
        assert_allclose(_np(w_after), _np(w_before), rtol=1e-6)


def test_depthwise_loads_files_with_legacy_iteration_key():
    """Older versions saved QDepthwiseConv2DBatchnorm's `iteration` twice.

    The generic Layer saving already stores it as variable "2"; the extra
    "iteration" key made loading fail with "expected 3 variables, received 4".
    """
    cls, shape, kwargs = CASES[2].values
    model, x = _trained_model(cls, shape, kwargs)
    layer = model.get_layer("fused")

    store = {}
    keras.layers.Layer.save_own_variables(layer, store)  # "0", "1", "2"
    store["iteration"] = _np(layer._iteration)  # what old versions added

    inputs = layers.Input(shape)
    fresh = cls(name="fused", bias_quantizer="quantized_bits(8,3,1)", **kwargs)
    keras.Model(inputs, fresh(inputs))
    fresh.load_own_variables(store)
    assert int(_np(fresh._iteration)) == int(_np(layer._iteration))
    assert_allclose(_np(fresh.depthwise_kernel), _np(layer.depthwise_kernel))
