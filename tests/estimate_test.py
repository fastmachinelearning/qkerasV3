"""Tests for qkeras.estimate: accumulator sizing and model operation stats."""

import keras
import numpy as np
from keras import layers

from qkeras import QActivation, QConv2D, QDense
from qkeras.estimate import (
    analyze_accumulator,
    analyze_accumulator_from_sample,
    extract_model_operations,
    print_qstats,
)


def _np(x):
    """Tensor/variable -> numpy on every backend (np.array() fails on torch
    tensors that require grad)."""
    return keras.ops.convert_to_numpy(x)


def _model():
    inputs = layers.Input((6,))
    x = QDense(
        4,
        kernel_quantizer="quantized_bits(4,0,1)",
        bias_quantizer="quantized_bits(4,0,1)",
        name="d1",
    )(inputs)
    x = QActivation("quantized_relu(4)", name="a1")(x)
    x = QDense(
        2,
        kernel_quantizer="quantized_bits(4,0,1)",
        bias_quantizer="quantized_bits(4,0,1)",
        name="d2",
    )(x)
    return keras.Model(inputs, x)


def _set_weights(model, value):
    for name in ("d1", "d2"):
        layer = model.get_layer(name)
        k, b = layer.get_weights()
        layer.set_weights([np.full_like(k, value), np.zeros_like(b)])


def test_analyze_accumulator_known_weights():
    model = _model()
    _set_weights(model, 0.5)
    # d1: 6 inputs * 0.5 * max_input(2.0) = 6 -> 3 bits;
    # d2: 4 inputs * 0.5 * 1.0 = 2 -> 1 bit
    sizes = analyze_accumulator(model, {"d1": (0.0, 2.0), "d2": (0.0, 1.0)})
    assert sizes == {"d1": 3, "d2": 1}


def test_analyze_accumulator_grows_with_input_range():
    model = _model()
    small = analyze_accumulator(model, {"d1": (0.0, 1.0), "d2": (0.0, 1.0)})
    large = analyze_accumulator(model, {"d1": (-64.0, 64.0), "d2": (0.0, 1.0)})
    assert large["d1"] > small["d1"]
    assert large["d2"] == small["d2"]


def test_analyze_accumulator_from_sample_matches_explicit_ranges():
    """Regression: from_sample passed backend tensors and crashed (bool AddV2)."""
    model = _model()
    x = np.random.default_rng(0).uniform(0, 1, size=(16, 6)).astype("float32")
    from_sample = analyze_accumulator_from_sample(model, x)

    probe = keras.Model(
        model.inputs, [model.get_layer("d1").input, model.get_layer("d2").input]
    )
    in_d1, in_d2 = (_np(t) for t in probe(x))
    explicit = analyze_accumulator(
        model,
        {
            "d1": (float(in_d1.min()), float(in_d1.max())),
            "d2": (float(in_d2.min()), float(in_d2.max())),
        },
    )
    assert from_sample == explicit


def test_extract_model_operations_counts_macs():
    inputs = layers.Input((8, 8, 3))
    x = QConv2D(
        4,
        3,
        kernel_quantizer="quantized_bits(4,0,1)",
        bias_quantizer="quantized_bits(4,0,1)",
        name="conv",
    )(inputs)
    x = QActivation("quantized_relu(4)")(x)
    x = layers.Flatten()(x)
    x = QDense(
        2,
        kernel_quantizer="quantized_bits(4,0,1)",
        bias_quantizer="quantized_bits(4,0,1)",
        name="dense",
    )(x)
    model = keras.Model(inputs, x)

    ops = extract_model_operations(model)
    # conv: 6x6 outputs * 4 filters * 3x3x3 kernel; dense: 144 inputs * 2 outputs
    assert ops["conv"]["number_of_operations"] == 6 * 6 * 4 * 3 * 3 * 3
    assert ops["dense"]["number_of_operations"] == 6 * 6 * 4 * 2


def test_print_qstats_runs(capsys):
    print_qstats(_model())
    out = capsys.readouterr().out
    assert "Number of operations in model" in out
    assert "d1" in out and "d2" in out
