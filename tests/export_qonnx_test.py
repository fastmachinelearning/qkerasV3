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
"""Tests for qkeras.export.to_qonnx (runs on every Keras backend)."""

import keras
import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("qonnx")

from conftest import half_grid_inputs  # noqa: E402

from qkeras import zoo  # noqa: E402
from qkeras.export import (  # noqa: E402
    compare_qonnx,
    exactness_report,
    keras_reference,
    run_qonnx,
    to_qonnx,
)
from qkeras.export.testing import random_inputs, randomize_bn  # noqa: E402


def _assert_exact(cmp, skip=()):
    for i, b in enumerate(cmp.bit_exact):
        if i not in skip:
            assert b == 1.0, str(cmp)


def test_kitchen_sink_bit_exact(kitchen_sink):
    x = random_inputs(kitchen_sink, 16, scale=0.7)
    # outputs[1] is a float Softmax after the last quantizer: ulp-close only
    cmp = compare_qonnx(kitchen_sink, to_qonnx(kitchen_sink), x)
    _assert_exact(cmp, skip=(1,))
    assert cmp.max_ulp[1] <= 8


def test_rounding_ties_bit_exact(kitchen_sink):
    x = half_grid_inputs((16, 16, 3), 2.0**-7, n=16)
    _assert_exact(compare_qonnx(kitchen_sink, to_qonnx(kitchen_sink), x), skip=(1,))


def test_conv1d_bit_exact(conv1d_model):
    x = random_inputs(conv1d_model, 16, scale=1.5)
    _assert_exact(compare_qonnx(conv1d_model, to_qonnx(conv1d_model), x))


def test_structure(kitchen_sink):
    mw = to_qonnx(kitchen_sink)
    types = [n.op_type for n in mw.graph.node]
    assert "Quant" in types and "BipolarQuant" in types
    for n in mw.graph.node:
        if n.op_type == "Quant":
            attrs = {a.name: a for a in n.attribute}
            assert attrs["rounding_mode"].s in (b"ROUND", b"HALF_UP")
    producer = {o: n.op_type for n in mw.graph.node for o in n.output}
    for n in mw.graph.node:
        if n.op_type in ("Conv", "MatMul"):
            assert producer.get(n.input[1]) in ("Quant", "BipolarQuant"), n.name


def test_onnx_layout(kitchen_sink):
    mw = to_qonnx(kitchen_sink, io_layout="onnx")
    assert mw.get_tensor_shape(mw.graph.input[0].name) == [1, 3, 16, 16]
    x = random_inputs(kitchen_sink, 4, scale=0.7)
    ref = keras_reference(kitchen_sink, x)
    got = run_qonnx(mw, np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
    np.testing.assert_array_equal(got[0], ref[0])


def test_hls4ml_preset_structure():
    m = randomize_bn(zoo.get("kws_ds_cnn", w_bits=4, a_bits=4))
    mw = to_qonnx(m, preset="hls4ml")
    types = [n.op_type for n in mw.graph.node]
    assert "BatchNormalization" in types
    assert "GlobalAveragePool" in types and "ReduceSum" not in types
    assert mw.get_tensor_shape(mw.graph.input[0].name) == [1, 1, 49, 10]
    need = {"group", "pads", "strides", "dilations", "kernel_shape"}
    for n in mw.graph.node:
        if n.op_type == "Conv":
            assert need <= {a.name for a in n.attribute}


def test_global_pool_and_flatten_need_no_transpose():
    mw = to_qonnx(zoo.get("ic_resnet8", w_bits=4, a_bits=4), io_layout="onnx")
    types = [n.op_type for n in mw.graph.node]
    assert "GlobalAveragePool" in types and "Transpose" not in types


@pytest.mark.parametrize(
    "name", ["kws_ds_cnn", "ic_resnet8", "ad_autoencoder", "har_cnn1d", "digits_cnn"]
)
def test_zoo_bit_exact(name):
    keras.utils.set_random_seed(1)
    m = randomize_bn(zoo.get(name, w_bits=6, a_bits=6))
    x = random_inputs(m, 8)
    _assert_exact(compare_qonnx(m, to_qonnx(m), x))


def test_certificate():
    rep = exactness_report(zoo.get("kws_ds_cnn", w_bits=4, a_bits=4))
    assert rep.certified, str(rep)
    inp = keras.Input((8, 8, 1))
    from qkeras import QConv2D, quantized_bits, quantized_relu

    y = QConv2D(
        4,
        3,
        kernel_quantizer=quantized_bits(4, 0, 1, alpha=1),
        activation=quantized_relu(4, 1),
    )(inp)
    rep = exactness_report(keras.Model(inp, y))
    assert not rep.certified and "QActivation" in rep.layers[0].reason
