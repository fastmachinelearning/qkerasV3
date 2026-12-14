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
"""Shared models for the qkeras.export / qkeras.zoo tests."""

import keras
import numpy as np
import pytest

from qkeras import (
    QActivation,
    QAveragePooling2D,
    QBatchNormalization,
    QConv1D,
    QConv2D,
    QDense,
    QDepthwiseConv2D,
    QSeparableConv2D,
    binary,
    quantized_bits,
    quantized_relu,
    ternary,
)
from qkeras.export.testing import randomize_bn


@pytest.fixture
def kitchen_sink():
    """Exercises most supported layers, branches and two outputs."""
    keras.utils.set_random_seed(3)
    w4 = lambda: quantized_bits(4, 0, 1, alpha=1)  # noqa: E731
    b8 = lambda: quantized_bits(8, 3, alpha=1)  # noqa: E731
    inp = keras.Input((16, 16, 3), name="img")
    x = QActivation(quantized_bits(8, 0, alpha=1))(inp)
    x = keras.layers.ZeroPadding2D(((1, 0), (0, 1)))(x)
    x = QConv2D(
        8,
        3,
        strides=2,
        padding="same",
        kernel_quantizer=quantized_bits(4, 0, 1),
        bias_quantizer=b8(),
    )(x)
    x = keras.layers.BatchNormalization()(x)
    x = QActivation(quantized_relu(6, 2))(x)
    a = QDepthwiseConv2D(
        3,
        padding="same",
        depth_multiplier=2,
        depthwise_quantizer=w4(),
        bias_quantizer=b8(),
    )(x)
    a = QActivation(quantized_bits(6, 2, alpha=1))(a)
    b = QSeparableConv2D(
        16,
        3,
        padding="same",
        depthwise_quantizer=w4(),
        pointwise_quantizer=w4(),
        use_bias=False,
    )(x)
    b = QBatchNormalization(
        gamma_quantizer=quantized_bits(8, 2, alpha=1),
        beta_quantizer=quantized_bits(8, 2, alpha=1),
    )(b)
    b = QActivation(quantized_bits(6, 2, alpha=1))(b)
    y = keras.layers.Add()([a, b])
    c = QConv2D(4, 1, kernel_quantizer=ternary(alpha=1), use_bias=False)(y)
    c = QActivation(quantized_relu(4, 1))(c)
    y = keras.layers.Concatenate()([y, c])
    y = keras.layers.MaxPooling2D()(y)
    y = keras.layers.UpSampling2D()(y)
    y = QAveragePooling2D(
        2,
        average_quantizer=quantized_bits(8, 0, alpha=1),
        activation=quantized_relu(8, 3),
    )(y)
    y = keras.layers.Reshape((4 * 4 * 20,))(y)
    y = QDense(
        16,
        kernel_quantizer=binary(alpha=1),
        bias_quantizer=b8(),
        activation=quantized_relu(8, 4),
    )(y)
    y = keras.layers.Dropout(0.5)(y)
    logits = QDense(
        5,
        kernel_quantizer=quantized_bits(6, 0, 1),
        bias_quantizer=b8(),
        name="logits",
    )(y)
    probs = keras.layers.Softmax(name="probs")(logits)
    return randomize_bn(keras.Model(inp, [logits, probs]))


@pytest.fixture
def conv1d_model():
    keras.utils.set_random_seed(4)
    inp = keras.Input((32, 6))
    x = QActivation(quantized_bits(8, 1, alpha=1))(inp)
    x = QConv1D(
        8,
        5,
        padding="causal",
        kernel_quantizer=quantized_bits(5, 0, 1),
        bias_quantizer=quantized_bits(8, 3, alpha=1),
        activation=quantized_relu(6, 2),
    )(x)
    x = QConv1D(
        8,
        3,
        padding="same",
        dilation_rate=2,
        kernel_quantizer=quantized_bits(5, 0, 1, alpha=1),
        use_bias=False,
    )(x)
    x = keras.layers.BatchNormalization()(x)
    x = QActivation(quantized_relu(6, 2))(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    out = QDense(
        3,
        kernel_quantizer=quantized_bits(6, 0, 1),
        bias_quantizer=quantized_bits(8, 3, alpha=1),
    )(x)
    return randomize_bn(keras.Model(inp, out))


def half_grid_inputs(shape, step, n=64, lo=-1.2, hi=1.2, seed=0):
    """Inputs lying exactly on rounding ties (k + 0.5) * step."""
    rng = np.random.default_rng(seed)
    k = rng.integers(int(lo / step), int(hi / step), size=(n, *shape))
    return ((k + 0.5) * step).astype(np.float32)
