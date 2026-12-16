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
"""QKerasV3 -> QONNX exporter.

Emits a standard ONNX graph (NCHW internally, as ONNX ``Conv`` requires) with
QONNX ``Quant`` / ``BipolarQuant`` nodes for every QKeras quantizer:

* weight / bias quantizers  -> ``Quant`` on the initializer (per-channel scale
  where QKeras uses per-channel auto_po2 scales)
* activation quantizers     -> ``Quant``
  (``quantized_relu`` -> ``Relu`` + unsigned ``Quant``)

By default the graph keeps Keras' channels-last I/O (``io_layout="keras"``) and
inserts the minimum number of ``Transpose`` nodes; use ``io_layout="onnx"`` to
get a pure NCHW model (what FINN expects). hls4ml users can run
``qonnx.transformation.channels_last.ConvertToChannelsLastAndClean`` on either.

The exporter is pure NumPy + onnx, so it works with any Keras 3 backend.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from ._graph import GNode, Graph, UnsupportedLayerError, mro_names, walk
from ._params import bn_params, mac_params
from ._quant import QuantSpec, activation_spec, is_qkeras_quantizer, minimise_scale

QONNX_DOMAIN = "qonnx.custom_op.general"
OPSET = 13


class _B:
    """Tiny ONNX graph builder with lazy layout conversion."""

    def __init__(self):
        self.nodes: list[onnx.NodeProto] = []
        self.inits: list[onnx.TensorProto] = []
        self._names: set[str] = set()
        # keras tensor key -> {"cl"|"cf": onnx name}
        self.t: dict[str, dict[str, str]] = {}
        self.rank: dict[str, int] = {}
        self.quant_count = 0

    def uniq(self, hint: str) -> str:
        hint = hint.replace(":", "_").replace("/", "_")
        n, i = hint, 1
        while n in self._names:
            n = f"{hint}_{i}"
            i += 1
        self._names.add(n)
        return n

    def const(self, hint: str, arr) -> str:
        arr = np.asarray(arr)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        n = self.uniq(hint)
        self.inits.append(numpy_helper.from_array(arr, n))
        return n

    def op(
        self,
        op_type: str,
        inputs: list[str],
        hint: str,
        domain: str | None = None,
        **attrs,
    ) -> str:
        out = self.uniq(hint)
        node = helper.make_node(
            op_type, inputs, [out], name=self.uniq(hint + "_" + op_type), **attrs
        )
        if domain:
            node.domain = domain
        self.nodes.append(node)
        return out

    # -- layouts --------------------------------------------------------------
    def set(self, key: str, name: str, layout: str, rank: int):
        self.t[key] = {layout if rank > 2 else "cl": name}
        self.rank[key] = rank

    def get(self, key: str, layout: str) -> str:
        r = self.rank[key]
        d = self.t[key]
        if r <= 2:
            return d["cl"]
        if layout in d:
            return d[layout]
        src = next(iter(d))
        if layout == "cf":  # NHWC -> NCHW
            perm = [0, r - 1] + list(range(1, r - 1))
        else:
            perm = [0] + list(range(2, r)) + [1]
        out = self.op("Transpose", [d[src]], f"{key}_{layout}", perm=perm)
        d[layout] = out
        return out

    def layout_of(self, key: str) -> str:
        return next(iter(self.t[key]))

    # -- quantization ---------------------------------------------------------
    def quant(
        self, x: str, spec: QuantSpec, hint: str, scale: np.ndarray | None = None
    ) -> str:
        if spec.kind == "const":
            return x
        if spec.relu:
            x = self.op("Relu", [x], hint + "_relu")
        s = minimise_scale(spec.scale if scale is None else scale)
        self.quant_count += 1
        if spec.kind == "bipolar":
            y = self.op(
                "BipolarQuant",
                [x, self.const(hint + "_scale", s)],
                hint + "_bq",
                domain=QONNX_DOMAIN,
            )
        else:
            y = self.op(
                "Quant",
                [
                    x,
                    self.const(hint + "_scale", s),
                    self.const(hint + "_zeropt", np.float32(0)),
                    self.const(hint + "_bitwidth", np.float32(spec.bits)),
                ],
                hint + "_q",
                domain=QONNX_DOMAIN,
                signed=int(spec.signed),
                narrow=int(spec.narrow),
                rounding_mode=spec.rounding,
            )
        if spec.post_scale is not None:
            y = self.op(
                "Mul",
                [y, self.const(hint + "_alpha", minimise_scale(spec.post_scale))],
                hint + "_alpha",
            )
        if spec.upper_clip is not None:
            y = self.op(
                "Min",
                [y, self.const(hint + "_ub", np.float32(spec.upper_clip))],
                hint + "_ub",
            )
        return y


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _act_name(act) -> str:
    if act is None:
        return "linear"
    return getattr(act, "__name__", type(act).__name__)


def _tuple(v, n):
    if isinstance(v, int):
        return (v,) * n
    return tuple(v)


def _same_pads(in_sp, k, s, d):
    pads_b, pads_e = [], []
    for i, kk, ss, dd in zip(in_sp, k, s, d):
        if i is None:
            return None
        eff = (kk - 1) * dd + 1
        out = -(-i // ss)
        tot = max((out - 1) * ss + eff - i, 0)
        pads_b.append(tot // 2)
        pads_e.append(tot - tot // 2)
    return pads_b + pads_e


def _conv_pads(padding, in_sp, k, s, d):
    if padding == "valid":
        return {"pads": [0] * (2 * len(k))}
    if padding == "causal":
        return {"pads": [(k[0] - 1) * d[0], 0]}
    p = _same_pads(in_sp, k, s, d)
    if p is None:
        return {"auto_pad": "SAME_UPPER"}
    return {"pads": p}


class QONNXExporter:
    def __init__(
        self,
        model,
        batch_size: int | None = 1,
        io_layout: str = "keras",
        strict: bool = True,
        bn_mode: str = "affine",
        qgap_mode: str = "exact",
    ):
        self.qgap_mode = qgap_mode
        if bn_mode not in ("affine", "batchnorm"):
            raise ValueError("bn_mode must be 'affine' or 'batchnorm'")
        self.bn_mode = bn_mode
        if io_layout not in ("keras", "onnx"):
            raise ValueError("io_layout must be 'keras' or 'onnx'")
        self.model = model
        self.g: Graph = walk(model)
        self.batch = batch_size
        self.io_layout = io_layout
        self.strict = strict
        self.b = _B()
        self.notes: list[str] = []

    # -- activations ------------------------------------------------------------
    def activation(self, key_in: str, act, hint: str) -> tuple[str, str]:
        """Apply `act` to tensor `key_in`; returns (onnx_name, layout)."""
        b = self.b
        lay = b.layout_of(key_in)
        if act is None:
            return b.get(key_in, lay), lay
        if is_qkeras_quantizer(act):
            spec = activation_spec(act)
            if spec.post_scale is not None and np.ndim(spec.post_scale) > 0:
                lay = "cl"  # per-channel alpha is expressed in Keras layout
            return b.quant(b.get(key_in, lay), spec, hint), lay
        n = _act_name(act)
        x = b.get(key_in, lay)
        if n in ("linear", "identity"):
            return x, lay
        if n == "relu":
            return b.op("Relu", [x], hint + "_relu"), lay
        if n == "relu6":
            return b.op(
                "Clip",
                [
                    x,
                    b.const(hint + "_lo", np.float32(0)),
                    b.const(hint + "_hi", np.float32(6)),
                ],
                hint,
            ), lay
        if n == "sigmoid":
            return b.op("Sigmoid", [x], hint + "_sigmoid"), lay
        if n == "tanh":
            return b.op("Tanh", [x], hint + "_tanh"), lay
        if n == "hard_sigmoid":
            return b.op(
                "HardSigmoid", [x], hint + "_hsig", alpha=1.0 / 6.0, beta=0.5
            ), lay
        if n in ("silu", "swish"):
            s = b.op("Sigmoid", [x], hint + "_sig")
            return b.op("Mul", [x, s], hint + "_silu"), lay
        if n == "softmax":
            x = b.get(key_in, "cl")
            return b.op("Softmax", [x], hint + "_softmax", axis=-1), "cl"
        if n == "elu":
            return b.op("Elu", [x], hint + "_elu"), lay
        raise UnsupportedLayerError(f"activation '{n}' is not supported")

    def _finish(self, node: GNode, name: str, layout: str):
        self.b.set(node.outputs[0], name, layout, len(node.out_shapes[0]))

    def _post_act(self, node: GNode, y: str, layout: str, act):
        tmp = node.outputs[0] + "__pre"
        self.b.set(tmp, y, layout, len(node.out_shapes[0]))
        y2, lay2 = self.activation(tmp, act, node.layer.name)
        self._finish(node, y2, lay2)

    # -- weight helpers -------------------------------------------------------
    def _wconst(self, hint, p, transform):
        """Initializer (+Quant) for a baked Param, with ONNX layout transform."""
        b = self.b
        w = transform(p.value)
        c = b.const(hint, w.astype(np.float32))
        if p.spec is None or p.spec.kind == "const":
            if p.spec is not None and p.spec.kind == "const":
                self.notes.append(
                    f"{hint}: {p.spec.name} has no integer grid; "
                    "exported as float constant"
                )
            return c
        s_full = np.broadcast_to(np.asarray(p.spec.scale, np.float32), p.value.shape)
        s = transform(np.ascontiguousarray(s_full))
        check = QuantSpec(**{**p.spec.__dict__, "scale": s}).apply(w)
        if not np.array_equal(check, w):
            bad = np.mean(check != w)
            msg = (
                f"{hint}: Quant({p.spec.name}) is not idempotent on QKeras "
                f"weights ({bad:.2%} differ)"
            )
            if self.strict:
                raise ValueError(msg)
            warnings.warn(msg)
        return b.quant(c, p.spec, hint, scale=s)

    # -- layer handlers -------------------------------------------------------
    def h_dense(self, node: GNode):
        b, L = self.b, node.layer
        p = mac_params(L)
        x = b.get(node.inputs[0], "cl")
        w = self._wconst(L.name + "_kernel", p["kernel"], lambda a: a)
        y = b.op("MatMul", [x, w], L.name + "_matmul")
        if p["bias"] is not None:
            y = b.op(
                "Add",
                [y, self._wconst(L.name + "_bias", p["bias"], lambda a: a)],
                L.name + "_bias",
            )
        self._post_act(node, y, "cl", L.activation)

    def h_conv(self, node: GNode):
        b, L = self.b, node.layer
        if getattr(L, "data_format", "channels_last") != "channels_last":
            raise UnsupportedLayerError(f"{L.name}: channels_first is not supported")
        nd = len(node.in_shapes[0]) - 2
        p = mac_params(L)
        k = _tuple(L.kernel_size, nd)
        s = _tuple(L.strides, nd)
        d = _tuple(L.dilation_rate, nd)
        in_sp = node.in_shapes[0][1:-1]
        pads = _conv_pads(L.padding, in_sp, k, s, d)
        x = b.get(node.inputs[0], "cf")
        cls = mro_names(L)
        perm = (nd + 1, nd) + tuple(range(nd))  # (k..., cin, cout) -> (cout, cin, k...)
        if "DepthwiseConv2D" in cls or "DepthwiseConv1D" in cls:
            cin = node.in_shapes[0][-1]
            mult = L.depth_multiplier

            def tw(a):  # (k..., cin, mult) -> (cin*mult, 1, k...)
                a = np.moveaxis(a, (nd, nd + 1), (0, 1))  # cin, mult, k...
                return np.ascontiguousarray(a.reshape((cin * mult, 1) + a.shape[2:]))

            ins = [x, self._wconst(L.name + "_dw", p["depthwise_kernel"], tw)]
            if p["bias"] is not None:
                ins.append(self._wconst(L.name + "_bias", p["bias"], lambda a: a))
            y = b.op(
                "Conv",
                ins,
                L.name + "_dwconv",
                kernel_shape=list(k),
                strides=list(s),
                dilations=list(d),
                group=cin,
                **pads,
            )
        elif "SeparableConv2D" in cls or "SeparableConv1D" in cls:
            cin = node.in_shapes[0][-1]
            mult = L.depth_multiplier

            def tw(a):
                a = np.moveaxis(a, (nd, nd + 1), (0, 1))
                return np.ascontiguousarray(a.reshape((cin * mult, 1) + a.shape[2:]))

            y = b.op(
                "Conv",
                [x, self._wconst(L.name + "_dw", p["depthwise_kernel"], tw)],
                L.name + "_dwconv",
                kernel_shape=list(k),
                strides=list(s),
                dilations=list(d),
                group=cin,
                **pads,
            )
            ins = [
                y,
                self._wconst(
                    L.name + "_pw",
                    p["pointwise_kernel"],
                    lambda a: np.ascontiguousarray(np.transpose(a, perm)),
                ),
            ]
            if p["bias"] is not None:
                ins.append(self._wconst(L.name + "_bias", p["bias"], lambda a: a))
            y = b.op(
                "Conv",
                ins,
                L.name + "_pwconv",
                kernel_shape=[1] * nd,
                strides=[1] * nd,
                dilations=[1] * nd,
                group=1,
                pads=[0] * (2 * nd),
            )
        else:
            if getattr(L, "groups", 1) != 1:
                raise UnsupportedLayerError(f"{L.name}: grouped conv")
            ins = [
                x,
                self._wconst(
                    L.name + "_kernel",
                    p["kernel"],
                    lambda a: np.ascontiguousarray(np.transpose(a, perm)),
                ),
            ]
            if p["bias"] is not None:
                ins.append(self._wconst(L.name + "_bias", p["bias"], lambda a: a))
            y = b.op(
                "Conv",
                ins,
                L.name + "_conv",
                kernel_shape=list(k),
                strides=list(s),
                dilations=list(d),
                group=1,
                **pads,
            )
        self._post_act(node, y, "cf", L.activation)

    def h_bn(self, node: GNode):
        b, L = self.b, node.layer
        bp = bn_params(L)
        r = len(node.in_shapes[0])
        if bp.axis not in (-1, r - 1):
            raise UnsupportedLayerError(f"{L.name}: BatchNormalization axis={bp.axis}")
        x = b.get(node.inputs[0], "cf")
        C = bp.mean.shape[0]
        if bp.quantized or self.bn_mode == "affine":
            sh = (C,) + (1,) * (r - 2)
            if bp.form == "centered":
                x = b.op(
                    "Sub",
                    [x, b.const(L.name + "_mean", bp.mean.reshape(sh))],
                    L.name + "_sub",
                )
            y = b.op(
                "Mul",
                [x, b.const(L.name + "_inv", bp.inv.reshape(sh))],
                L.name + "_mul",
            )
            y = b.op(
                "Add",
                [y, b.const(L.name + "_off", bp.off.reshape(sh))],
                L.name + "_add",
            )
        else:
            g = bp.gamma if bp.gamma is not None else np.ones(C, np.float32)
            be = bp.beta if bp.beta is not None else np.zeros(C, np.float32)
            y = b.op(
                "BatchNormalization",
                [
                    x,
                    b.const(L.name + "_gamma", g),
                    b.const(L.name + "_beta", be),
                    b.const(L.name + "_mean", bp.mean),
                    b.const(L.name + "_var", bp.var),
                ],
                L.name + "_bn",
                epsilon=bp.epsilon,
            )
        self._finish(node, y, "cf")

    def h_activation(self, node: GNode):
        L = node.layer
        y, lay = self.activation(node.inputs[0], L.activation, L.name)
        self._finish(node, y, lay)

    def h_relu(self, node: GNode):
        b, L = self.b, node.layer
        lay = b.layout_of(node.inputs[0])
        x = b.get(node.inputs[0], lay)
        ns = float(np.asarray(L.negative_slope))
        mv = None if L.max_value is None else float(np.asarray(L.max_value))
        th = float(np.asarray(L.threshold))
        if th != 0:
            raise UnsupportedLayerError(f"{L.name}: ReLU threshold")
        y = (
            b.op("LeakyRelu", [x], L.name, alpha=ns)
            if ns
            else b.op("Relu", [x], L.name)
        )
        if mv is not None:
            y = b.op(
                "Min", [y, b.const(L.name + "_max", np.float32(mv))], L.name + "_max"
            )
        self._finish(node, y, lay)

    def h_leaky(self, node: GNode):
        b, L = self.b, node.layer
        lay = b.layout_of(node.inputs[0])
        a = float(getattr(L, "negative_slope", getattr(L, "alpha", 0.3)))
        self._finish(
            node, b.op("LeakyRelu", [b.get(node.inputs[0], lay)], L.name, alpha=a), lay
        )

    def h_softmax(self, node: GNode):
        b, L = self.b, node.layer
        ax = L.axis if isinstance(L.axis, int) else L.axis[0]
        if ax not in (-1, len(node.in_shapes[0]) - 1):
            raise UnsupportedLayerError(f"{L.name}: Softmax axis={ax}")
        self._finish(
            node, b.op("Softmax", [b.get(node.inputs[0], "cl")], L.name, axis=-1), "cl"
        )

    def h_identity(self, node: GNode):
        b = self.b
        k = node.inputs[0]
        b.t[node.outputs[0]] = dict(b.t[k])
        b.rank[node.outputs[0]] = b.rank[k]

    def h_pool(self, node: GNode):
        b, L = self.b, node.layer
        cls = mro_names(L)
        nd = len(node.in_shapes[0]) - 2
        k = _tuple(L.pool_size, nd)
        s = _tuple(L.strides if L.strides is not None else L.pool_size, nd)
        pads = _conv_pads(L.padding, node.in_shapes[0][1:-1], k, s, (1,) * nd)
        x = b.get(node.inputs[0], "cf")
        in_sp = tuple(node.in_shapes[0][1:-1])
        is_global = (
            L.padding == "valid"
            and tuple(k) == in_sp
            and all(o == 1 for o in node.out_shapes[0][1:-1])
        )
        if any(c.startswith("MaxPooling") for c in cls):
            if is_global:  # identical result, better supported downstream (hls4ml/FINN)
                y = b.op("GlobalMaxPool", [x], L.name)
            else:
                y = b.op(
                    "MaxPool",
                    [x],
                    L.name,
                    kernel_shape=list(k),
                    strides=list(s),
                    **pads,
                )
            self._finish(node, y, "cf")
            return
        aq = (
            getattr(L, "average_quantizer_internal", None)
            if getattr(L, "average_quantizer", None)
            else None
        )
        if aq is not None:
            area = float(np.prod(k))
            qf = float(np.asarray(_eval_q(aq, 1.0 / area)))
            x = b.op(
                "Mul",
                [x, b.const(L.name + "_area", np.float32(area))],
                L.name + "_area",
            )
            y = b.op(
                "AveragePool",
                [x],
                L.name,
                kernel_shape=list(k),
                strides=list(s),
                count_include_pad=0,
                **pads,
            )
            y = b.op(
                "Mul", [y, b.const(L.name + "_qinv", np.float32(qf))], L.name + "_qinv"
            )
        elif is_global:
            y = b.op("GlobalAveragePool", [x], L.name)
        else:
            y = b.op(
                "AveragePool",
                [x],
                L.name,
                kernel_shape=list(k),
                strides=list(s),
                count_include_pad=0,
                **pads,
            )
        self._post_act(node, y, "cf", getattr(L, "activation", None))

    def h_gpool(self, node: GNode):
        b, L = self.b, node.layer
        cls = mro_names(L)
        r = len(node.in_shapes[0])
        x = b.get(node.inputs[0], "cf")
        keep = bool(getattr(L, "keepdims", False))
        aq = (
            getattr(L, "average_quantizer_internal", None)
            if getattr(L, "average_quantizer", None)
            else None
        )
        if any(c.startswith("GlobalMaxPooling") for c in cls):
            y = b.op("GlobalMaxPool", [x], L.name)
        elif aq is not None and self.qgap_mode == "global":
            area = float(np.prod(node.in_shapes[0][1:-1]))
            qf = float(np.asarray(_eval_q(aq, 1.0 / area)))
            y = b.op("GlobalAveragePool", [x], L.name)
            y = b.op(
                "Mul",
                [y, b.const(L.name + "_qinv", np.float32(qf * area))],
                L.name + "_qinv",
            )
            if not _is_po2(area):
                self.notes.append(
                    f"{L.name}: qgap_mode='global' rescales by area*q(1/area); "
                    f"not float-bit-exact (area={area:g})"
                )
        elif aq is not None:
            area = float(np.prod(node.in_shapes[0][1:-1]))
            qf = float(np.asarray(_eval_q(aq, 1.0 / area)))
            y = b.op(
                "ReduceSum",
                [x, b.const(L.name + "_axes", np.arange(2, r, dtype=np.int64))],
                L.name + "_sum",
                keepdims=1,
            )
            y = b.op(
                "Mul", [y, b.const(L.name + "_qinv", np.float32(qf))], L.name + "_qinv"
            )
        else:
            y = b.op("GlobalAveragePool", [x], L.name)
        if keep:
            self._post_act(node, y, "cf", getattr(L, "activation", None))
            return
        y = b.op("Flatten", [y], L.name + "_flat", axis=1)
        self._post_act(node, y, "cl", getattr(L, "activation", None))

    def h_flatten(self, node: GNode):
        b, L = self.b, node.layer
        k = node.inputs[0]
        sp = node.in_shapes[0][1:-1]
        # with 1x1(x1) spatial extent NCHW and NHWC flatten identically
        lay = b.layout_of(k) if sp and all(d == 1 for d in sp) else "cl"
        y = b.op("Flatten", [b.get(k, lay)], L.name, axis=1)
        self._finish(node, y, "cl")

    def h_reshape(self, node: GNode):
        b, L = self.b, node.layer
        shp = np.array([0] + list(L.target_shape), dtype=np.int64)
        y = b.op(
            "Reshape",
            [b.get(node.inputs[0], "cl"), b.const(L.name + "_shape", shp)],
            L.name,
        )
        self._finish(node, y, "cl")

    def h_merge(self, node: GNode):
        b, L = self.b, node.layer
        cls = type(L).__name__
        lay = b.layout_of(node.inputs[0])
        xs = [b.get(k, lay) for k in node.inputs]
        r = len(node.out_shapes[0])
        if cls == "Concatenate":
            ax = L.axis % r
            if lay == "cf" and r > 2:
                ax = 1 if ax == r - 1 else ax + 1
            self._finish(node, b.op("Concat", xs, L.name, axis=ax), lay)
            return
        opmap = {
            "Add": "Add",
            "Subtract": "Sub",
            "Multiply": "Mul",
            "Maximum": "Max",
            "Minimum": "Min",
            "Average": "Add",
        }
        if cls not in opmap:
            raise UnsupportedLayerError(cls)
        y = xs[0]
        for i, xi in enumerate(xs[1:]):
            y = b.op(opmap[cls], [y, xi], f"{L.name}_{i}")
        if cls == "Average":
            y = b.op(
                "Mul",
                [y, b.const(L.name + "_n", np.float32(1.0 / len(xs)))],
                L.name + "_avg",
            )
        self._finish(node, y, lay)

    def h_zeropad(self, node: GNode):
        b, L = self.b, node.layer
        r = len(node.in_shapes[0])
        pad = L.padding  # ((t,b),(l,r)) for 2D, (l,r) for 1D
        if r == 3:
            pad = (pad,)
        pb = [0, 0] + [p[0] for p in pad]
        pe = [0, 0] + [p[1] for p in pad]
        y = b.op(
            "Pad",
            [
                b.get(node.inputs[0], "cf"),
                b.const(L.name + "_pads", np.array(pb + pe, np.int64)),
            ],
            L.name,
        )
        self._finish(node, y, "cf")

    def h_upsample(self, node: GNode):
        b, L = self.b, node.layer
        if getattr(L, "interpolation", "nearest") != "nearest":
            raise UnsupportedLayerError("UpSampling2D(interpolation!='nearest')")
        sz = _tuple(L.size, 2)
        sc = np.array([1, 1, *sz], np.float32)
        y = b.op(
            "Resize",
            [b.get(node.inputs[0], "cf"), "", b.const(L.name + "_scales", sc)],
            L.name,
            mode="nearest",
            nearest_mode="floor",
            coordinate_transformation_mode="asymmetric",
        )
        self._finish(node, y, "cf")

    HANDLERS = [
        (("QDense", "Dense"), "h_dense"),
        (
            (
                "QDepthwiseConv2D",
                "DepthwiseConv2D",
                "DepthwiseConv1D",
                "QSeparableConv2D",
                "SeparableConv2D",
                "QSeparableConv1D",
                "SeparableConv1D",
                "QConv2D",
                "Conv2D",
                "QConv1D",
                "Conv1D",
            ),
            "h_conv",
        ),
        (("QBatchNormalization", "BatchNormalization"), "h_bn"),
        (("QActivation", "Activation"), "h_activation"),
        (("ReLU",), "h_relu"),
        (("LeakyReLU",), "h_leaky"),
        (("Softmax",), "h_softmax"),
        (
            (
                "Dropout",
                "SpatialDropout1D",
                "SpatialDropout2D",
                "GaussianNoise",
                "GaussianDropout",
                "ActivityRegularization",
                "AlphaDropout",
            ),
            "h_identity",
        ),
        (
            (
                "MaxPooling1D",
                "MaxPooling2D",
                "AveragePooling1D",
                "AveragePooling2D",
                "QAveragePooling2D",
            ),
            "h_pool",
        ),
        (
            (
                "GlobalAveragePooling1D",
                "GlobalAveragePooling2D",
                "GlobalMaxPooling1D",
                "GlobalMaxPooling2D",
                "QGlobalAveragePooling2D",
            ),
            "h_gpool",
        ),
        (("Flatten",), "h_flatten"),
        (("Reshape",), "h_reshape"),
        (
            (
                "Add",
                "Subtract",
                "Multiply",
                "Maximum",
                "Minimum",
                "Average",
                "Concatenate",
            ),
            "h_merge",
        ),
        (("ZeroPadding1D", "ZeroPadding2D"), "h_zeropad"),
        (("UpSampling2D",), "h_upsample"),
    ]

    def handler_for(self, layer):
        names = mro_names(layer)
        for n in names:  # most specific class first
            for keys, h in self.HANDLERS:
                if n in keys:
                    return getattr(self, h)
        raise UnsupportedLayerError(
            f"layer {layer.name} ({type(layer).__name__}) is not supported "
            "by the QONNX exporter"
        )

    # -- main -------------------------------------------------------------------
    def build(self) -> onnx.ModelProto:
        b, g = self.b, self.g
        graph_inputs = []
        for k in g.inputs:
            shp = list(g.shapes[k])
            shp[0] = self.batch if self.batch else "N"
            r = len(shp)
            if self.io_layout == "onnx" and r > 2:
                shp = [shp[0], shp[-1]] + shp[1:-1]
                lay = "cf"
            else:
                lay = "cl"
            name = b.uniq(k)
            graph_inputs.append(
                helper.make_tensor_value_info(name, TensorProto.FLOAT, shp)
            )
            b.set(k, name, lay, r)
        for node in g.nodes:
            self.handler_for(node.layer)(node)
        graph_outputs = []
        for k in g.outputs:
            shp = list(g.shapes[k])
            shp[0] = self.batch if self.batch else "N"
            r = len(shp)
            want = "cf" if (self.io_layout == "onnx" and r > 2) else "cl"
            if want == "cf":
                shp = [shp[0], shp[-1]] + shp[1:-1]
            src = b.get(k, want)
            out = b.op("Identity", [src], k + "_out")
            graph_outputs.append(
                helper.make_tensor_value_info(out, TensorProto.FLOAT, shp)
            )
        graph = helper.make_graph(
            b.nodes,
            getattr(self.model, "name", "qkeras_model"),
            graph_inputs,
            graph_outputs,
            b.inits,
        )
        m = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", OPSET),
                helper.make_opsetid(QONNX_DOMAIN, 1),
            ],
            producer_name="qkeras.export",
        )
        m.ir_version = 8
        return m


def _is_po2(v: float) -> bool:
    e = np.log2(v)
    return bool(e == np.round(e))


def _eval_q(q, v):
    import keras

    return keras.ops.convert_to_numpy(q(keras.ops.convert_to_tensor(np.float32(v))))


def to_qonnx(
    model,
    path: str | None = None,
    batch_size: int | None = 1,
    io_layout: str = "keras",
    cleanup: bool = True,
    strict: bool = True,
    bn_mode: str | None = None,
    qgap_mode: str | None = None,
    preset: str | None = None,
) -> Any:
    """Export a QKeras(-v3) model to QONNX.

    Args:
      model: Functional or Sequential Keras 3 model with QKeras layers.
      path: where to save the ``.onnx`` file (optional).
      batch_size: fixed batch dimension (FINN/hls4ml want 1); None -> symbolic.
      io_layout: "keras" keeps channels-last inputs/outputs, "onnx" exposes NCHW.
      cleanup: run qonnx shape/datatype inference & cleanup (if qonnx is installed).
      strict: raise if a weight Quant node would not reproduce QKeras' weights exactly.
      bn_mode: "affine" emits BatchNorm as Mul/Add with the exact inference
        constants (bit-exact vs QKeras); "batchnorm" emits an ONNX
        BatchNormalization node (runtimes evaluate it with their own float formula).
      qgap_mode: QGlobalAveragePooling2D with an average_quantizer -> "exact"
        (ReduceSum * q(1/area), bit-exact) or "global"
        (GlobalAveragePool * area*q(1/area)).
      preset: None (bit-exact defaults: io_layout="keras", bn_mode="affine",
        qgap_mode="exact"), "hls4ml" (io_layout="onnx", bn_mode="batchnorm",
        qgap_mode="global" -> run qonnx ConvertToChannelsLastAndClean next) or
        "finn" (io_layout="onnx", bn_mode="batchnorm"). Explicit args override.

    Returns:
      ``qonnx.core.modelwrapper.ModelWrapper`` if qonnx is installed,
      else ``onnx.ModelProto``.
    """
    presets = {
        None: {"bn_mode": "affine", "qgap_mode": "exact"},
        "hls4ml": {"bn_mode": "batchnorm", "qgap_mode": "global", "io_layout": "onnx"},
        "finn": {"bn_mode": "batchnorm", "qgap_mode": "exact", "io_layout": "onnx"},
    }
    if preset not in presets:
        raise ValueError(f"unknown preset {preset!r}")
    pr = presets[preset]
    io_layout = (
        pr.get("io_layout", io_layout) if io_layout == "keras" and preset else io_layout
    )
    exp = QONNXExporter(
        model,
        batch_size=batch_size,
        io_layout=io_layout,
        strict=strict,
        bn_mode=bn_mode or pr["bn_mode"],
        qgap_mode=qgap_mode or pr["qgap_mode"],
    )
    proto = exp.build()
    for n in exp.notes:
        warnings.warn(n)
    try:
        from qonnx.core.modelwrapper import ModelWrapper
    except ImportError:  # pragma: no cover
        onnx.checker.check_model(proto)
        if path:
            onnx.save(proto, path)
        return proto
    mw = ModelWrapper(proto)
    if cleanup:
        from qonnx.util.cleanup import cleanup_model

        mw = cleanup_model(mw)
    if path:
        mw.save(path)
    return mw
