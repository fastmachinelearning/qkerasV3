"""Tests for OctaveConv2D and QOctaveConv2D."""

import keras
import numpy as np
import pytest
from keras import layers

from qkeras import QActivation, QConv2D, QSeparableConv2D
from qkeras.qoctave import GetActivationSuffix, OctaveConv2D, QOctaveConv2D

QUANT = dict(
    kernel_quantizer="quantized_bits(4,0,1)",
    bias_quantizer="quantized_bits(4,0,1)",
    depthwise_quantizer="quantized_bits(4,0,1)",
    pointwise_quantizer="quantized_bits(4,0,1)",
    activation="quantized_relu(4)",
)


def _octave_model(fn, filters, alphas, use_separable, **kwargs):
    """Stack of octave convs: input -> alpha[0] -> alpha[1] -> ...

    Returns a model with both the high- and low-frequency outputs (the low
    output is None when the last alpha is 0).
    """
    inputs = layers.Input((16, 16, 4))
    x_h, x_l = inputs, None
    for idx, alpha in enumerate(alphas):
        x_h, x_l = fn(
            filters,
            (3, 3),
            alpha,
            padding="same",
            use_separable=use_separable,
            name=f"oct{idx}",
            **kwargs,
        )([x_h, x_l])
    outputs = [t for t in (x_h, x_l) if t is not None]
    return keras.Model(inputs, outputs)


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("use_separable", [True, False])
def test_octave_high_and_low_frequency_shapes(quantized, use_separable):
    fn = QOctaveConv2D if quantized else OctaveConv2D
    kwargs = QUANT if quantized else dict(activation="relu")
    model = _octave_model(fn, 8, [0.5, 0.5], use_separable, **kwargs)

    x = np.random.rand(2, 16, 16, 4).astype("float32")
    high, low = model(x)
    # alpha=0.5 splits the 8 filters evenly; low frequency is at half resolution
    assert tuple(high.shape) == (2, 16, 16, 4)
    assert tuple(low.shape) == (2, 8, 8, 4)


@pytest.mark.parametrize("quantized", [True, False])
def test_octave_alpha_zero_merges_back_to_one_path(quantized):
    fn = QOctaveConv2D if quantized else OctaveConv2D
    kwargs = QUANT if quantized else dict(activation="relu")
    model = _octave_model(fn, 8, [0.5, 0.0], True, **kwargs)

    out = model(np.random.rand(2, 16, 16, 4).astype("float32"))
    out = out[0] if isinstance(out, (list, tuple)) else out
    assert tuple(out.shape) == (2, 16, 16, 8)


def test_qoctave_uses_quantized_layers():
    model = _octave_model(QOctaveConv2D, 8, [0.5], False, **QUANT)
    types = {type(layer) for layer in model.layers}
    assert QConv2D in types
    assert QActivation in types
    for layer in model.layers:
        if isinstance(layer, QConv2D):
            assert "quantized_bits(4,0,1" in str(layer.kernel_quantizer_internal)

    model = _octave_model(QOctaveConv2D, 8, [0.5], True, **QUANT)
    assert any(isinstance(layer, QSeparableConv2D) for layer in model.layers)


def test_octave_trains_one_step():
    model = _octave_model(QOctaveConv2D, 4, [0.5, 0.0], True, **QUANT)
    model.compile(optimizer="adam", loss="mse")
    x = np.random.rand(4, 16, 16, 4).astype("float32")
    y = np.random.rand(4, 16, 16, 4).astype("float32")
    history = model.fit(x, y, epochs=1, verbose=0)
    assert np.isfinite(history.history["loss"][0])


@pytest.mark.parametrize(
    "activation,expected",
    [
        (None, "linear"),
        ("quantized_relu(4)", "qr4"),
        ("quantized_tanh(8)", "qt8"),
        ("quantized_bits(16,6)", "qb16_6"),
        ("quantized_po2(4)", "q2"),
    ],
)
def test_get_activation_suffix(activation, expected):
    assert GetActivationSuffix(activation) == expected


def test_qoctave_low_to_low_uses_pointwise_quantizer():
    """Regression: the low->low path used the depthwise quantizer for pointwise."""
    model = _octave_model(
        QOctaveConv2D,
        8,
        [0.5, 0.5],
        True,
        depthwise_quantizer="quantized_bits(4,0,1)",
        pointwise_quantizer="quantized_bits(6,2,1)",
    )
    sep = [l for l in model.layers if isinstance(l, QSeparableConv2D)]
    assert any(l.name.endswith("_c_l_to_l") for l in sep)
    for layer in sep:
        assert str(layer.pointwise_quantizer_internal).startswith(
            "quantized_bits(6,2,1"
        )
        assert str(layer.depthwise_quantizer_internal).startswith(
            "quantized_bits(4,0,1"
        )
