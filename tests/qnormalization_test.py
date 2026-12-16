"""Tests for QBatchNormalization."""

import os

import keras
import numpy as np
import pytest
from keras import layers
from numpy.testing import assert_allclose

from qkeras import QBatchNormalization


def _np(x):
    """Tensor/variable -> numpy on every backend (np.array() fails on torch
    tensors that require grad)."""
    return keras.ops.convert_to_numpy(x)


def _model(**kwargs):
    inputs = layers.Input((6,))
    outputs = QBatchNormalization(name="qbn", **kwargs)(inputs)
    return keras.Model(inputs, outputs)


def _data(seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(32, 6)) * 3.0 + 1.0).astype("float32")


NO_QUANT = dict(
    beta_quantizer=None,
    gamma_quantizer=None,
    mean_quantizer=None,
    variance_quantizer=None,
)


@pytest.mark.parametrize(
    "shape,axis",
    [((32, 6), -1), ((4, 5, 5, 6), -1), ((4, 5, 5, 6), 3), ((4, 6, 5, 5), 1)],
)
def test_unquantized_matches_keras_batchnorm(shape, axis):
    """With all quantizers off, QBatchNormalization is plain BatchNormalization.

    Regression test: with Keras 3 the default axis=-1 was not excluded from the
    reduction axes, so training mode normalized over all axes (one scalar mean
    instead of one per feature) and updated the moving statistics wrongly.
    """
    x = (np.random.default_rng(1).normal(size=shape) * 3.0 + 1.0).astype("float32")
    qbn = QBatchNormalization(axis=axis, momentum=0.9, **NO_QUANT)
    ref = layers.BatchNormalization(axis=axis, momentum=0.9)
    ref.build(shape)
    qbn.build(shape)
    ref.set_weights([w + 0.3 for w in ref.get_weights()])
    qbn.set_weights(ref.get_weights())

    for training in (True, False):
        assert_allclose(
            _np(qbn(x, training=training)),
            _np(ref(x, training=training)),
            rtol=1e-5,
            atol=1e-5,
        )
    assert_allclose(_np(qbn.moving_mean), _np(ref.moving_mean), rtol=1e-5)
    assert_allclose(_np(qbn.moving_variance), _np(ref.moving_variance), rtol=1e-5)


def test_training_normalizes_and_updates_moving_stats():
    x = _data()
    model = _model(momentum=0.0, **NO_QUANT)
    y = _np(model(x, training=True))

    # batch statistics are used in training mode
    assert_allclose(y.mean(axis=0), 0.0, atol=1e-4)
    assert_allclose(y.std(axis=0), 1.0, atol=1e-2)

    # with momentum=0 the moving statistics become the batch statistics
    layer = model.get_layer("qbn")
    assert_allclose(_np(layer.moving_mean), x.mean(axis=0), rtol=1e-4)
    assert_allclose(_np(layer.moving_variance), x.var(axis=0), rtol=1e-3)


def test_inference_uses_quantized_parameters():
    """In inference mode the default po2 quantizers are applied to the params."""
    x = _data()
    model = _model()
    layer = model.get_layer("qbn")
    layer.set_weights(
        [
            np.full(6, 1.3, "float32"),  # gamma
            np.full(6, 0.3, "float32"),  # beta
            np.full(6, 0.7, "float32"),  # moving_mean
            np.full(6, 3.0, "float32"),  # moving_variance
        ]
    )
    y = _np(model(x, training=False))

    gamma = _np(layer.gamma_quantizer_internal(layer.gamma))
    beta = _np(layer.beta_quantizer_internal(layer.beta))
    mean = _np(layer.mean_quantizer_internal(layer.moving_mean))
    var = _np(layer.variance_quantizer_internal(layer.moving_variance))
    expected = gamma * (x - mean) / np.sqrt(var + layer.epsilon) + beta
    assert_allclose(y, expected, rtol=1e-5, atol=1e-5)

    # the quantized values differ from the raw ones (otherwise the test is moot)
    assert not np.allclose(gamma, 1.3)


@pytest.mark.parametrize("center,scale", [(True, False), (False, True), (False, False)])
def test_center_scale_options(center, scale):
    x = _data()
    model = _model(center=center, scale=scale)
    layer = model.get_layer("qbn")
    assert (layer.beta is not None) == center
    assert (layer.gamma is not None) == scale
    assert model(x, training=False).shape == x.shape
    assert model(x, training=True).shape == x.shape


def test_config_round_trip_and_save_load(tmp_path):
    x = _data()
    model = _model(
        gamma_quantizer="quantized_relu_po2(4, 8)",
        beta_quantizer="quantized_po2(4)",
        momentum=0.9,
        epsilon=1e-2,
    )
    model(x, training=True)

    layer = model.get_layer("qbn")
    clone = QBatchNormalization.from_config(layer.get_config())
    assert str(clone.gamma_quantizer_internal) == str(layer.gamma_quantizer_internal)
    assert clone.epsilon == layer.epsilon

    path = os.path.join(tmp_path, "qbn.keras")
    model.save(path)
    loaded = keras.models.load_model(path)
    assert_allclose(
        _np(loaded(x, training=False)), _np(model(x, training=False)), rtol=1e-6
    )
