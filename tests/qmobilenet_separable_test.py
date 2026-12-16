"""Tests for QMobileNetSeparableConv2D."""

import keras
import numpy as np
import pytest
from keras import layers

from qkeras import QActivation
from qkeras.qconvolutional import QMobileNetSeparableConv2D


def _np(x):
    """Tensor/variable -> numpy on every backend (np.array() fails on torch
    tensors that require grad)."""
    return keras.ops.convert_to_numpy(x)


@pytest.mark.parametrize("padding,expected_hw", [("valid", 6), ("same", 8)])
def test_qmobilenet_separable_shapes_and_training(padding, expected_hw):
    inputs = layers.Input((8, 8, 3))
    outputs = QMobileNetSeparableConv2D(
        4,
        (3, 3),
        padding=padding,
        depthwise_quantizer="quantized_bits(4,0,1)",
        pointwise_quantizer="quantized_bits(4,0,1)",
        bias_quantizer="quantized_bits(4,0,1)",
        depthwise_activation="quantized_relu(4)",
        # the final activation is a Keras Activation unless a QActivation is given
        activation=QActivation("quantized_relu(4)"),
    )(inputs)
    model = keras.Model(inputs, outputs)

    x = np.random.default_rng(0).uniform(size=(4, 8, 8, 3)).astype("float32")
    y = model(x)
    assert tuple(y.shape) == (4, expected_hw, expected_hw, 4)
    assert np.all(_np(y) >= 0)  # quantized_relu output

    model.compile(optimizer="adam", loss="mse")
    history = model.fit(x, np.zeros_like(_np(y)), epochs=1, verbose=0)
    assert np.isfinite(history.history["loss"][0])


def test_qmobilenet_separable_pw_first_and_dropout():
    inputs = layers.Input((8, 8, 3))
    outputs = QMobileNetSeparableConv2D(
        4,
        (3, 3),
        pw_first=True,
        depthwise_dropout_rate=0.5,
        depthwise_quantizer="quantized_bits(4,0,1)",
        pointwise_quantizer="quantized_bits(4,0,1)",
        depthwise_activation="quantized_relu(4)",
        activation="relu",
    )(inputs)
    model = keras.Model(inputs, outputs)
    names = [l.name for l in model.layers]
    assert names.index(next(n for n in names if n.endswith("_pw"))) < names.index(
        next(n for n in names if n.endswith("_dw"))
    )
    assert any(isinstance(l, layers.Dropout) for l in model.layers)
    y = model(np.random.default_rng(1).uniform(size=(2, 8, 8, 3)).astype("float32"))
    assert tuple(y.shape) == (2, 6, 6, 4)
