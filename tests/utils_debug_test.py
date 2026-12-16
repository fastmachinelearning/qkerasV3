"""Tests for the debugging helpers in qkeras.utils and the package namespace."""

import os

import keras
import numpy as np
import pytest
from keras import layers

import qkeras
import qkeras.utils as qutils
from qkeras import QActivation, QDense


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


X = np.random.default_rng(0).uniform(-1, 1, size=(8, 6)).astype("float32")


def test_qkeras_utils_is_the_qkeras_module():
    """Regression: wildcard imports made `qkeras.utils` resolve to keras.utils."""
    assert qkeras.utils.__name__ == "qkeras.utils"
    assert qutils.__name__ == "qkeras.utils"
    from qkeras import utils

    assert utils is qutils
    assert hasattr(qkeras.utils, "model_quantize")


def test_quantized_model_debug_prints_ranges(capsys):
    qutils.quantized_model_debug(_model(), X)
    out = capsys.readouterr().out
    for name in ("d1", "a1", "d2"):
        assert name in out


def test_quantized_model_debug_requires_plt_for_plot():
    with pytest.raises(AssertionError):
        qutils.quantized_model_debug(_model(), X, plot=True)


@pytest.mark.parametrize("layers_to_dump", [["a1"], ["d1", "a1", "d2"]])
def test_quantized_model_dump_writes_outputs(tmp_path, layers_to_dump):
    """Regression: with one layer, only the first sample was dumped."""
    model = _model()
    out_dir = os.path.join(tmp_path, "dump")
    qutils.quantized_model_dump(
        model, X, output_dir=out_dir, layers_to_dump=layers_to_dump
    )
    assert sorted(os.listdir(out_dir)) == sorted(f"{n}.bin" for n in layers_to_dump)

    for name in layers_to_dump:
        dumped = np.fromfile(os.path.join(out_dir, f"{name}.bin"), dtype=np.float32)
        expected = keras.Model(model.inputs, model.get_layer(name).output)(X)
        np.testing.assert_allclose(dumped, _np(expected).ravel(), rtol=1e-6)


def test_print_model_sparsity(capsys):
    model = _model()
    layer = model.get_layer("d1")
    k, b = layer.get_weights()
    k[:, :2] = 0.0  # half the kernel is zero
    layer.set_weights([k, b])
    qutils.print_model_sparsity(model)
    out = capsys.readouterr().out
    assert "d1" in out
    assert "0.5" in out
