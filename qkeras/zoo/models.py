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
"""Quantized (QKeras-v3) reference architectures for mobile / edge use.

The first four follow the MLPerf Tiny benchmark networks; the others cover
common phone workloads. Every model

* quantizes its input (so the first MAC already runs on an integer grid),
* re-quantizes every branch before a residual ``Add``,
* uses power-of-two weight scales and averages whose divisor is a power of two
  (or a QKeras ``average_quantizer``),

which is what makes the LiteRT export provably bit-exact
(see ``qkeras.export.exactness_report``). Weights are randomly initialised –
train them with ``model.fit`` as with any Keras model.
"""

from __future__ import annotations

from dataclasses import dataclass

import keras
from keras import layers

from ..qconvolutional import QConv1D, QConv2D, QDepthwiseConv2D
from ..qlayers import QActivation, QDense
from ..qpooling import QGlobalAveragePooling2D
from ..quantizers import quantized_bits, quantized_relu


@dataclass
class QCfg:
    """Bit-width configuration shared by the zoo builders."""

    w_bits: int = 8  # weights
    a_bits: int = 8  # activations (unsigned, after ReLU)
    a_int: int = 2  # integer bits of activations  -> range [0, 2**a_int)
    in_bits: int = 8  # model input
    in_int: int = 0  # input integer bits (signed)  -> range [-2**in_int, 2**in_int)
    b_bits: int = 12  # biases
    b_int: int = 4
    w_alpha: object = 1  # 1 -> fixed po2 grid; "auto_po2" -> per-channel po2 scale

    def w(self):
        return quantized_bits(self.w_bits, 0, 1, alpha=self.w_alpha)

    def b(self):
        return quantized_bits(self.b_bits, self.b_int, alpha=1)

    def relu(self):
        return quantized_relu(self.a_bits, self.a_int)

    def lin(self, integer=None):
        """signed activation quantizer (linear bottlenecks / residual branches)"""
        return quantized_bits(
            self.a_bits, self.a_int if integer is None else integer, alpha=1
        )

    def inp(self):
        return quantized_bits(self.in_bits, self.in_int, alpha=1)


def _cfg(cfg, kw):
    cfg = cfg or QCfg()
    for k, v in kw.items():
        if not hasattr(cfg, k):
            raise TypeError(f"unknown option {k}")
        setattr(cfg, k, v)
    return cfg


def _conv_bn(x, c: QCfg, filters, k, s=1, name=None, act=True, padding="same"):
    x = QConv2D(
        filters,
        k,
        strides=s,
        padding=padding,
        use_bias=False,
        kernel_quantizer=c.w(),
        name=name,
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return QActivation(c.relu() if act else c.lin(), name=f"{name}_act")(x)


def _dw_bn(x, c: QCfg, s=1, name=None):
    x = QDepthwiseConv2D(
        3,
        strides=s,
        padding="same",
        use_bias=False,
        depthwise_quantizer=c.w(),
        name=name,
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return QActivation(c.relu(), name=f"{name}_act")(x)


def _head(x, c: QCfg, classes):
    x = QGlobalAveragePooling2D(
        average_quantizer=quantized_bits(8, 0, alpha=1), name="gap"
    )(x)
    x = QActivation(c.relu(), name="gap_act")(x)
    return QDense(classes, kernel_quantizer=c.w(), bias_quantizer=c.b(), name="logits")(
        x
    )


def _div8(v, a):
    return max(8, int(v * a + 4) // 8 * 8)


# ---------------------------------------------------------------------------
def vww_mobilenet_v1(input_shape=(96, 96, 3), classes=2, alpha=0.25, cfg=None, **kw):
    """MLPerf Tiny Visual Wake Words: MobileNetV1 (width 0.25) at 96x96."""
    c = _cfg(cfg, kw)
    inp = keras.Input(input_shape, name="image")
    x = QActivation(c.inp(), name="in_q")(inp)
    x = _conv_bn(x, c, _div8(32, alpha), 3, 2, name="conv0")
    plan = (
        [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)]
        + [(512, 1)] * 5
        + [(1024, 2), (1024, 1)]
    )
    for i, (f, s) in enumerate(plan):
        x = _dw_bn(x, c, s, name=f"dw{i + 1}")
        x = _conv_bn(x, c, _div8(f, alpha), 1, name=f"pw{i + 1}")
    out = _head(x, c, classes)
    return keras.Model(inp, out, name="vww_mobilenet_v1")


def kws_ds_cnn(input_shape=(49, 10, 1), classes=12, filters=64, cfg=None, **kw):
    """MLPerf Tiny Keyword Spotting: DS-CNN on 49x10 MFCCs (Speech Commands)."""
    c = _cfg(cfg, kw)
    inp = keras.Input(input_shape, name="mfcc")
    x = QActivation(c.inp(), name="in_q")(inp)
    x = _conv_bn(x, c, filters, (10, 4), (2, 2), name="conv0")
    for i in range(4):
        x = _dw_bn(x, c, 1, name=f"dw{i + 1}")
        x = _conv_bn(x, c, filters, 1, name=f"pw{i + 1}")
    out = _head(x, c, classes)  # 25x5 average -> quantized 1/area keeps it exact
    return keras.Model(inp, out, name="kws_ds_cnn")


def ic_resnet8(input_shape=(32, 32, 3), classes=10, cfg=None, **kw):
    """MLPerf Tiny Image Classification: ResNet-8 for CIFAR-10."""
    c = _cfg(cfg, kw)
    inp = keras.Input(input_shape, name="image")
    x = QActivation(c.inp(), name="in_q")(inp)
    x = _conv_bn(x, c, 16, 3, name="conv0")
    for i, (f, s) in enumerate([(16, 1), (32, 2), (64, 2)]):
        y = _conv_bn(x, c, f, 3, s, name=f"s{i}_a")
        y = _conv_bn(y, c, f, 3, 1, act=False, name=f"s{i}_b")
        if s != 1 or i > 0:
            sc = QConv2D(
                f,
                1,
                strides=s,
                kernel_quantizer=c.w(),
                bias_quantizer=c.b(),
                name=f"s{i}_sc",
            )(x)
            sc = QActivation(c.lin(), name=f"s{i}_sc_q")(sc)
        else:
            sc = x
        x = layers.Add(name=f"s{i}_add")([y, sc])
        x = QActivation(c.relu(), name=f"s{i}_out")(x)
    x = layers.AveragePooling2D(8, name="pool")(x)  # 8x8 -> area 64 (power of two)
    x = layers.Flatten(name="flatten")(x)
    out = QDense(classes, kernel_quantizer=c.w(), bias_quantizer=c.b(), name="logits")(
        x
    )
    return keras.Model(inp, out, name="ic_resnet8")


def ad_autoencoder(input_dim=640, hidden=128, bottleneck=8, cfg=None, **kw):
    """MLPerf Tiny Anomaly Detection: dense autoencoder on 5x128 log-mel frames."""
    c = _cfg(cfg, kw)
    inp = keras.Input((input_dim,), name="logmel")
    x = QActivation(c.inp(), name="in_q")(inp)
    for i, u in enumerate([hidden] * 4 + [bottleneck] + [hidden] * 4):
        x = QDense(u, kernel_quantizer=c.w(), bias_quantizer=c.b(), name=f"fc{i}")(x)
        x = layers.BatchNormalization(name=f"fc{i}_bn")(x)
        x = QActivation(c.relu(), name=f"fc{i}_act")(x)
    out = QDense(input_dim, kernel_quantizer=c.w(), bias_quantizer=c.b(), name="recon")(
        x
    )
    return keras.Model(inp, out, name="ad_autoencoder")


def mobilenet_v2(input_shape=(128, 128, 3), classes=1000, alpha=0.35, cfg=None, **kw):
    """MobileNetV2 (inverted residuals, linear bottlenecks) for on-device vision."""
    c = _cfg(cfg, kw)
    inp = keras.Input(input_shape, name="image")
    x = QActivation(c.inp(), name="in_q")(inp)
    x = _conv_bn(x, c, _div8(32, alpha), 3, 2, name="conv0")
    cin = _div8(32, alpha)
    blk = 0
    for t, ch, n, s in [
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]:
        cout = _div8(ch, alpha)
        for j in range(n):
            st = s if j == 0 else 1
            y = x
            if t != 1:
                y = _conv_bn(y, c, cin * t, 1, name=f"b{blk}_exp")
            y = _dw_bn(y, c, st, name=f"b{blk}_dw")
            y = _conv_bn(
                y, c, cout, 1, act=False, name=f"b{blk}_proj"
            )  # linear bottleneck
            if st == 1 and cin == cout:
                y = layers.Add(name=f"b{blk}_add")([x, y])
                y = QActivation(c.lin(), name=f"b{blk}_add_q")(y)
            x, cin = y, cout
            blk += 1
    x = _conv_bn(x, c, 1280 if alpha <= 1 else _div8(1280, alpha), 1, name="conv_last")
    out = _head(x, c, classes)
    return keras.Model(inp, out, name="mobilenet_v2")


def har_cnn1d(input_shape=(128, 9), classes=6, cfg=None, **kw):
    """Human-activity recognition from phone IMU windows (UCI-HAR, 128x9)."""
    c = _cfg(cfg, kw)
    inp = keras.Input(input_shape, name="imu")
    x = QActivation(c.inp(), name="in_q")(inp)
    for i, f in enumerate([32, 32, 64, 64]):
        x = QConv1D(
            f,
            5,
            padding="same",
            use_bias=False,
            kernel_quantizer=c.w(),
            name=f"conv{i}",
        )(x)
        x = layers.BatchNormalization(name=f"conv{i}_bn")(x)
        x = QActivation(c.relu(), name=f"conv{i}_act")(x)
        if i == 1:
            x = layers.MaxPooling1D(2, name="pool")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)  # 64 steps -> power of two
    x = QDense(
        64, kernel_quantizer=c.w(), bias_quantizer=c.b(), name="fc", activation=c.relu()
    )(x)
    out = QDense(classes, kernel_quantizer=c.w(), bias_quantizer=c.b(), name="logits")(
        x
    )
    return keras.Model(inp, out, name="har_cnn1d")


def digits_cnn(input_shape=(28, 28, 1), classes=10, cfg=None, **kw):
    """Small CNN for handwritten digits / on-device OCR snippets (MNIST)."""
    c = _cfg(cfg, kw)
    inp = keras.Input(input_shape, name="image")
    x = QActivation(c.inp(), name="in_q")(inp)
    x = QConv2D(
        16,
        3,
        kernel_quantizer=c.w(),
        bias_quantizer=c.b(),
        activation=c.relu(),
        name="conv0",
    )(x)
    x = layers.MaxPooling2D(name="pool0")(x)
    x = QConv2D(
        32,
        3,
        kernel_quantizer=c.w(),
        bias_quantizer=c.b(),
        activation=c.relu(),
        name="conv1",
    )(x)
    x = layers.MaxPooling2D(name="pool1")(x)
    x = layers.Flatten(name="flatten")(x)
    x = QDense(
        64, kernel_quantizer=c.w(), bias_quantizer=c.b(), activation=c.relu(), name="fc"
    )(x)
    out = QDense(classes, kernel_quantizer=c.w(), bias_quantizer=c.b(), name="logits")(
        x
    )
    return keras.Model(inp, out, name="digits_cnn")
