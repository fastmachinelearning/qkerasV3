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
"""QKerasV3 -> LiteRT (.tflite) exporter.

mode="exact" (default)
    A float32 LiteRT graph that reproduces QKeras inference bit-for-bit:

    * weights / biases are baked by running the QKeras quantizers eagerly
      (identical values to what the model uses),
    * activation quantizers are emitted by *calling the QKeras quantizer
      objects themselves* inside the traced function, so the LiteRT graph
      contains the same IEEE-754 op sequence (MUL, ROUND, MINIMUM/MAXIMUM, the
      straight-through ADD/SUB ...). TFLite ``ROUND`` is round-half-to-even,
      exactly like ``keras.ops.round``,
    * BatchNorm is kept as the reference ``x*inv + off`` and shielded from the
      converter's Conv/FC folding with a no-op ``MAXIMUM(x, -inf)`` barrier.

    Convolutions/matmuls are exact whenever their inputs and weights sit on
    power-of-two grids and the accumulator stays below 2**24 LSBs – the
    :func:`qkeras.export.exactness_report` certifies this per layer.

mode="int8"
    A fully-integer LiteRT model for NPUs/DSPs (EdgeTPU, NNAPI, Hexagon...).
    TFLite's integer kernels use their own requantisation rounding, so this
    mode is *approximate*; use ``verify.compare_litert`` to measure agreement.

Requires the TensorFlow backend (``KERAS_BACKEND=tensorflow``).
"""

from __future__ import annotations

import warnings

import numpy as np

from ._graph import GNode, Graph, UnsupportedLayerError, mro_names, walk
from ._params import bn_params, mac_params
from ._quant import activation_spec, is_qkeras_quantizer


def _require_tf():
    import keras

    if keras.backend.backend() != "tensorflow":
        raise RuntimeError(
            "LiteRT export needs the TensorFlow backend. Save the model "
            "(model.save('m.keras')) and reload it in a process started with "
            "KERAS_BACKEND=tensorflow, or use the CLI: "
            "python -m qkeras.export litert m.keras"
        )
    import tensorflow as tf

    return tf


WEIGHTLESS_OK = {
    "QActivation",
    "Activation",
    "ReLU",
    "LeakyReLU",
    "Softmax",
    "Dropout",
    "SpatialDropout1D",
    "SpatialDropout2D",
    "GaussianNoise",
    "GaussianDropout",
    "ActivityRegularization",
    "MaxPooling1D",
    "MaxPooling2D",
    "AveragePooling1D",
    "AveragePooling2D",
    "QAveragePooling2D",
    "GlobalAveragePooling1D",
    "GlobalAveragePooling2D",
    "GlobalMaxPooling1D",
    "GlobalMaxPooling2D",
    "QGlobalAveragePooling2D",
    "Flatten",
    "Reshape",
    "Add",
    "Subtract",
    "Multiply",
    "Maximum",
    "Minimum",
    "Average",
    "Concatenate",
    "ZeroPadding1D",
    "ZeroPadding2D",
    "UpSampling2D",
    "Permute",
    "Cropping1D",
    "Cropping2D",
}


class _Emitter:
    def __init__(self, model, mode: str = "exact", preserve_bn: bool = True):
        self.tf = _require_tf()
        self.g: Graph = walk(model)
        self.mode = mode
        self.preserve_bn = preserve_bn
        self._consts: dict = {}
        self._prepare()

    # bake everything once, outside the trace
    def _prepare(self):
        for n in self.g.nodes:
            names = set(mro_names(n.layer))
            if names & {
                "Dense",
                "Conv1D",
                "Conv2D",
                "DepthwiseConv1D",
                "DepthwiseConv2D",
                "SeparableConv1D",
                "SeparableConv2D",
            }:
                if getattr(n.layer, "groups", 1) != 1:
                    raise UnsupportedLayerError(f"{n.layer.name}: grouped convolution")
                self._consts[n.layer.name] = mac_params(n.layer)
            elif "BatchNormalization" in names:
                self._consts[n.layer.name] = bn_params(n.layer)
            elif not (names & WEIGHTLESS_OK):
                raise UnsupportedLayerError(
                    f"layer {n.layer.name} ({type(n.layer).__name__}) is not "
                    "supported by the LiteRT exporter"
                )
            elif n.layer.weights:
                raise UnsupportedLayerError(
                    f"{n.layer.name}: unexpected weights on a {type(n.layer).__name__}"
                )

    # -- activation ----------------------------------------------------------
    def act(self, x, act):
        if act is None:
            return x
        if self.mode == "int8" and is_qkeras_quantizer(act):
            return self._int8_surrogate(x, act)
        return act(x)

    def _int8_surrogate(self, x, q):
        """Replace a fake-quantizer by its clipping range (the int8 converter
        then picks its own scales)."""
        tf = self.tf
        try:
            s = activation_spec(q)
        except Exception:
            return q(x)
        lo = (
            0.0
            if (s.relu or not s.signed)
            else float(s.qmin * np.max(s.effective_step()))
        )
        hi = float(s.qmax * np.max(s.effective_step()))
        return tf.clip_by_value(x, lo, hi)

    # -- layers ---------------------------------------------------------------
    def _barrier(self, x):
        # numerically a no-op; stops TFLite from folding the BN mul/add into
        # the preceding CONV_2D / FULLY_CONNECTED (which would change rounding)
        return self.tf.maximum(x, self.tf.constant(-np.inf, self.tf.float32))

    def mac(self, n: GNode, x):
        import keras

        tf = self.tf
        L = n.layer
        p = self._consts[L.name]
        names = set(mro_names(L))
        c = lambda a: tf.constant(a.value)  # noqa: E731
        padding = getattr(L, "padding", None)
        if padding == "causal":  # what keras.layers.Conv1D does internally
            k = (
                L.kernel_size[0]
                if not isinstance(L.kernel_size, int)
                else L.kernel_size
            )
            d = (
                L.dilation_rate[0]
                if not isinstance(L.dilation_rate, int)
                else L.dilation_rate
            )
            x = tf.pad(x, [[0, 0], [(k - 1) * d, 0], [0, 0]])
            padding = "valid"
        if "Dense" in names:
            y = (
                keras.ops.dot(x, c(p["kernel"]))
                if names & {"QDense"}
                else keras.ops.matmul(x, c(p["kernel"]))
            )
        elif names & {"DepthwiseConv1D", "DepthwiseConv2D"}:
            y = keras.ops.depthwise_conv(
                x,
                c(p["depthwise_kernel"]),
                strides=L.strides,
                padding=padding,
                dilation_rate=L.dilation_rate,
                data_format=L.data_format,
            )
        elif names & {"SeparableConv1D", "SeparableConv2D"}:
            y = keras.ops.separable_conv(
                x,
                c(p["depthwise_kernel"]),
                c(p["pointwise_kernel"]),
                strides=L.strides,
                padding=padding,
                dilation_rate=L.dilation_rate,
                data_format=L.data_format,
            )
        else:
            y = keras.ops.conv(
                x,
                c(p["kernel"]),
                strides=L.strides,
                padding=padding,
                dilation_rate=L.dilation_rate,
                data_format=L.data_format,
            )
        if p["bias"] is not None:
            y = y + c(p["bias"])
        return self.act(y, L.activation)

    def bn(self, n: GNode, x):
        tf = self.tf
        bp = self._consts[n.layer.name]
        if self.preserve_bn and self.mode == "exact":
            x = self._barrier(x)
        return x * tf.constant(bp.inv) + tf.constant(bp.off)

    def forward(self, *xs):
        env = dict(zip(self.g.inputs, xs))
        for n in self.g.nodes:
            ins = [env[k] for k in n.inputs]
            names = set(mro_names(n.layer))
            if n.layer.name in self._consts and "BatchNormalization" in names:
                outs = self.bn(n, ins[0])
            elif n.layer.name in self._consts:
                outs = self.mac(n, ins[0])
            elif names & {"QActivation", "Activation"}:
                outs = self.act(ins[0], n.layer.activation)
            elif (
                names & {"QAveragePooling2D", "QGlobalAveragePooling2D"}
                and self.mode == "int8"
            ):
                act = n.layer.activation
                n.layer.activation = None
                try:
                    outs = n.layer(ins[0])
                finally:
                    n.layer.activation = act
                outs = self.act(outs, act)
            else:
                outs = n.layer(ins if len(ins) > 1 else ins[0])
            if len(n.outputs) == 1:
                env[n.outputs[0]] = outs
            else:
                for k, o in zip(n.outputs, outs):
                    env[k] = o
        res = [env[k] for k in self.g.outputs]
        return res[0] if len(res) == 1 else res


def _input_specs(g: Graph, batch_size):
    import tensorflow as tf

    return [
        tf.TensorSpec([batch_size] + list(g.shapes[k][1:]), tf.float32, name=k)
        for k in g.inputs
    ]


def to_litert(
    model,
    path: str | None = None,
    mode: str = "exact",
    batch_size: int | None = 1,
    preserve_bn: bool = True,
    representative_data=None,
    int8_io: bool = False,
) -> bytes:
    """Convert a QKeras(-v3) model to a LiteRT flatbuffer.

    Args:
      model: Functional / Sequential Keras 3 model (TensorFlow backend).
      path: optional output ``.tflite`` path.
      mode: "exact" (bit-exact float32 graph) or "int8" (integer, approximate).
      batch_size: static batch dimension (1 for mobile); None -> dynamic.
      preserve_bn: keep BatchNorm unfused (required for bit-exactness).
      representative_data: iterable of input arrays for int8 calibration.
      int8_io: in int8 mode also make the model's inputs/outputs int8.

    Returns:
      the serialized model bytes.
    """
    tf = _require_tf()
    if mode not in ("exact", "int8"):
        raise ValueError("mode must be 'exact' or 'int8'")
    em = _Emitter(model, mode=mode, preserve_bn=preserve_bn)
    specs = _input_specs(em.g, batch_size)

    module = tf.Module()
    module.f = tf.function(em.forward, input_signature=specs, autograph=False)
    cf = module.f.get_concrete_function()
    conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], module)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if mode == "int8":
        if representative_data is None:
            raise ValueError(
                "int8 mode needs representative_data (an iterable of input batches)"
            )

        bs = batch_size or 1

        def gen():
            for item in representative_data:
                xs = list(item) if isinstance(item, (list, tuple)) else [item]
                xs = [np.asarray(v, np.float32) for v in xs]
                xs = [
                    v[None] if v.ndim == len(s.shape) - 1 else v
                    for v, s in zip(xs, specs)
                ]
                for i in range(0, xs[0].shape[0] - bs + 1, bs):
                    yield [v[i : i + bs] for v in xs]

        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if int8_io:
            conv.inference_input_type = tf.int8
            conv.inference_output_type = tf.int8
    with warnings.catch_warnings(), _quiet_stderr():
        warnings.simplefilter("ignore")
        tfl = conv.convert()
    if path:
        with open(path, "wb") as fh:
            fh.write(tfl)
    return tfl


class _quiet_stderr:
    """Silence the converter's C++ (absl) logging written to fd 2."""

    def __enter__(self):
        import os
        import sys

        try:
            sys.stderr.flush()
            self._fd = os.dup(2)
            self._null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(self._null, 2)
        except OSError:  # pragma: no cover
            self._fd = None
        return self

    def __exit__(self, *exc):
        import os

        if self._fd is not None:
            os.dup2(self._fd, 2)
            os.close(self._fd)
            os.close(self._null)
        return False


def litert_ops(tflite_model: bytes) -> list[str]:
    """List the builtin op names in a LiteRT model (in execution order)."""
    import contextlib
    import io

    import tensorflow as tf

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tf.lite.experimental.Analyzer.analyze(model_content=tflite_model)
    ops = []
    for raw in buf.getvalue().splitlines():
        line = raw.strip()
        if line.startswith("Op#"):
            ops.append(line.split()[1].split("(")[0])
    return ops
