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
"""Translate QKeras(-v3) quantizers into explicit integer-quantization specs.

A :class:`QuantSpec` describes

    y = post_scale * clip(round(x / scale), qmin, qmax) * scale

which is exactly the QONNX ``Quant`` operator (zero point is always 0 for QKeras).

QKeras rounding facts (qkeras-v3 1.x, verified against the source):

* ``quantized_bits`` / ``quantized_relu`` with a fixed (non-"auto") alpha use
  ``keras.ops.round``  -> round-half-to-even  (QONNX ``ROUND``, TFLite ``ROUND``).
  ``use_stochastic_rounding`` is passed positionally as the *training* flag of
  ``_round_through`` and therefore has no effect at inference time.
* ``alpha="auto"/"auto_po2"`` uses ``sign(x) * floor(|x|/s + 0.5)``
  -> round-half-away-from-zero (QONNX ``HALF_UP``) and a narrow symmetric range.
* The quantized range is clipped *after* rounding; because the bounds are
  integers this is identical to QONNX's clip-then-round.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class UnsupportedQuantizerError(NotImplementedError):
    pass


@dataclass
class QuantSpec:
    bits: int
    scale: np.ndarray  # quantization step, broadcastable to the tensor
    signed: bool
    narrow: bool
    rounding: str = "ROUND"
    kind: str = "int"  # "int" | "bipolar" | "const"
    relu: bool = False  # apply ReLU before quantizing (quantized_relu)
    post_scale: np.ndarray | None = None  # QKeras fixed alpha (applied after)
    upper_clip: float | None = None
    name: str = ""
    extra: dict = field(default_factory=dict)

    # -- integer range -----------------------------------------------------
    @property
    def qmin(self) -> int:
        if not self.signed:
            return 0
        return -(2 ** (self.bits - 1)) + (1 if self.narrow else 0)

    @property
    def qmax(self) -> int:
        return 2 ** (self.bits - 1) - 1 if self.signed else 2**self.bits - 1

    @property
    def is_po2(self) -> bool:
        s = np.asarray(self.scale, dtype=np.float64)
        if self.post_scale is not None:
            s = s * np.asarray(self.post_scale, dtype=np.float64)
        e = np.log2(s)
        return bool(np.all(np.isfinite(e)) and np.all(e == np.round(e)))

    def effective_step(self) -> np.ndarray:
        s = np.asarray(self.scale, dtype=np.float64)
        if self.post_scale is not None:
            s = s * np.asarray(self.post_scale, dtype=np.float64)
        return s

    def max_abs(self) -> float:
        return float(
            np.max(self.effective_step()) * max(abs(self.qmin), abs(self.qmax))
        )

    def apply(self, x: np.ndarray) -> np.ndarray:
        """NumPy reference of the QONNX Quant semantics for this spec."""
        x = np.asarray(x, dtype=np.float32)
        if self.kind == "const":
            return x
        if self.relu:
            x = np.maximum(x, 0)
        s = np.asarray(self.scale, dtype=np.float32)
        if self.kind == "bipolar":
            y = np.where(x / s >= 0, 1.0, -1.0).astype(np.float32) * s
        else:
            y = x / s
            y = np.clip(y, self.qmin, self.qmax)
            if self.rounding == "ROUND":
                y = np.round(y)
            elif self.rounding == "HALF_UP":
                y = np.sign(y) * np.floor(np.abs(y) + 0.5)
            else:
                raise ValueError(self.rounding)
            y = (y * s).astype(np.float32)
        if self.post_scale is not None:
            y = y * np.asarray(self.post_scale, dtype=np.float32)
        if self.upper_clip is not None:
            y = np.minimum(y, np.float32(self.upper_clip))
        return y


def _np(v):
    try:
        import keras

        return np.asarray(keras.ops.convert_to_numpy(v))
    except Exception:  # pragma: no cover
        return np.asarray(v)


def qname(q) -> str:
    return type(q).__name__


def is_qkeras_quantizer(obj) -> bool:
    try:
        from ..base_quantizer import BaseQuantizer
    except Exception:  # pragma: no cover
        return False
    return isinstance(obj, BaseQuantizer)


def _int_param(v):
    v = _np(v) if not isinstance(v, (int, float)) else v
    v = np.asarray(v)
    if v.size != 1:
        raise UnsupportedQuantizerError("per-element 'integer' bits are not supported")
    return int(v.reshape(()))


# ---------------------------------------------------------------------------
# activations (data-path quantizers)
# ---------------------------------------------------------------------------
def activation_spec(q) -> QuantSpec:
    """Spec for a quantizer used on activations (QActivation, layer activation,
    pooling activation). Raises UnsupportedQuantizerError for quantizers that
    have no exact integer-quantization equivalent."""
    n = qname(q)
    qnoise = float(np.asarray(_np(getattr(q, "qnoise_factor", 1.0))))
    if qnoise != 1.0:
        raise UnsupportedQuantizerError(
            f"{n}: qnoise_factor={qnoise} != 1 is not a pure quantizer"
        )

    if n == "quantized_bits":
        bits = int(q.bits)
        integer = _int_param(q.integer)
        if isinstance(q.alpha, str):
            raise UnsupportedQuantizerError(
                "quantized_bits(alpha='auto*') on activations computes a "
                "data-dependent scale"
            )
        unsigned_bits = bits - int(bool(q.keep_negative))
        if unsigned_bits <= 0:
            # 1-bit -> sign()  ( +1 for x >= 0 ), {0,1} if keep_negative=False
            if not q.keep_negative:
                raise UnsupportedQuantizerError(
                    "quantized_bits(1, keep_negative=False)"
                )
            post = None if q.alpha is None else np.asarray(q.alpha, np.float32)
            return QuantSpec(
                1,
                np.float32(1.0),
                True,
                False,
                kind="bipolar",
                post_scale=post,
                name=str(q),
            )
        step = np.float32(2.0**integer / 2.0**unsigned_bits)
        post = None
        if q.alpha is not None:
            a = np.asarray(_np(q.alpha), np.float32)
            if not np.all(a == 1.0):
                post = a
        return QuantSpec(
            bits=bits,
            scale=step,
            signed=bool(q.keep_negative),
            narrow=bool(q.symmetric) and bool(q.keep_negative),
            rounding="ROUND",
            post_scale=post,
            name=str(q),
        )

    if n == "quantized_relu":
        if q.use_sigmoid:
            raise UnsupportedQuantizerError("quantized_relu(use_sigmoid=1)")
        if q.negative_slope:
            raise UnsupportedQuantizerError("quantized_relu(negative_slope!=0)")
        bits = int(q.bits)
        integer = _int_param(q.integer)
        step = np.float32(2.0**integer / 2.0**bits)
        upper = None
        if (not q.is_quantized_clip) and q.relu_upper_bound:
            upper = float(q.relu_upper_bound)
        return QuantSpec(
            bits, step, False, False, "ROUND", relu=True, upper_clip=upper, name=str(q)
        )

    raise UnsupportedQuantizerError(f"activation quantizer {n} ({q}) is not supported")


# ---------------------------------------------------------------------------
# weights (constant tensors) – the baked values are produced by QKeras itself
# ---------------------------------------------------------------------------
def weight_spec(q, w_raw: np.ndarray, w_q: np.ndarray) -> QuantSpec:
    """Spec for a quantizer that was applied to a constant weight tensor.

    ``w_q`` are the values QKeras produced (``q(w_raw)``) – call this *after*
    calling the quantizer so that auto-scales are populated. The spec's scale
    is broadcast to the full weight shape; exporters reshape it with the same
    transform as the weight and then minimise it."""
    n = qname(q)
    full = w_q.shape

    if n == "quantized_bits":
        bits = int(q.bits)
        integer = _int_param(q.integer)
        unsigned_bits = bits - int(bool(q.keep_negative))
        m = 2.0**unsigned_bits
        m_i = 2.0**integer
        if unsigned_bits <= 0:
            s = np.broadcast_to(
                np.abs(w_q).max(axis=tuple(range(w_q.ndim - 1)), keepdims=True), full
            )
            return QuantSpec(
                1,
                np.where(s == 0, 1, s).astype(np.float32),
                True,
                False,
                kind="bipolar",
                name=str(q),
            )
        if isinstance(q.alpha, str):
            scale = np.asarray(_np(q.scale), np.float32)  # == best_scale * m
            step = np.broadcast_to(scale * np.float32(m_i / m), full).astype(np.float32)
            return QuantSpec(bits, step, True, True, "HALF_UP", name=str(q))
        step = np.float32(m_i / m)
        alpha = 1.0 if q.alpha is None else np.asarray(_np(q.alpha), np.float32)
        step_full = np.broadcast_to(
            np.float32(step) * np.asarray(alpha, np.float32), full
        ).astype(np.float32)
        return QuantSpec(
            bits,
            step_full,
            bool(q.keep_negative),
            bool(q.symmetric) and bool(q.keep_negative),
            "ROUND",
            name=str(q),
        )

    if n in ("binary", "stochastic_binary"):
        if getattr(q, "use_01", False):
            raise UnsupportedQuantizerError("binary(use_01=True)")
        red = tuple(range(w_q.ndim - 1))
        s = np.abs(w_q).max(axis=red, keepdims=True)
        s = np.broadcast_to(np.where(s == 0, 1, s), full).astype(np.float32)
        return QuantSpec(1, s, True, False, kind="bipolar", name=str(q))

    if n in ("ternary", "stochastic_ternary"):
        red = tuple(range(w_q.ndim - 1))
        s = np.abs(w_q).max(axis=red, keepdims=True)
        s = np.broadcast_to(np.where(s == 0, 1, s), full).astype(np.float32)
        return QuantSpec(2, s, True, True, "ROUND", name=str(q))

    # quantized_po2 & friends: values are already exact; no integer grid.
    return QuantSpec(0, np.float32(1), True, False, kind="const", name=str(q))


def bake(q, w) -> np.ndarray:
    """Run a QKeras quantizer eagerly on a weight tensor (any backend)."""
    import keras

    t = keras.ops.convert_to_tensor(np.asarray(_np(w), np.float32))
    return np.asarray(keras.ops.convert_to_numpy(q(t)), np.float32)


def minimise_scale(scale: np.ndarray) -> np.ndarray:
    """Collapse axes along which the scale is constant; scalar if uniform."""
    s = np.asarray(scale, np.float32)
    if s.ndim == 0:
        return s
    for ax in range(s.ndim):
        if s.shape[ax] > 1:
            first = np.take(s, [0], axis=ax)
            if np.all(s == first):
                s = first
    if s.size == 1:
        return np.float32(s.reshape(()))
    return s


# ---------------------------------------------------------------------------
# NumPy reference of QKeras inference math (used in tests / docs)
# ---------------------------------------------------------------------------
def qkeras_quantized_bits_np(
    x, bits, integer=0, symmetric=0, keep_negative=True, alpha=1.0
):
    x = np.asarray(x, np.float32)
    ub = bits - int(keep_negative)
    m = np.float32(2.0**ub)
    mi = np.float32(2.0**integer)
    p = x * m / mi
    c = np.clip(np.round(p), int(keep_negative) * (-m + symmetric), m - 1)
    xq = mi * c / m * np.float32(alpha)
    return x + (xq - x)  # QKeras' straight-through form (affects clipped values)


def qkeras_quantized_relu_np(x, bits, integer=0):
    x = np.asarray(x, np.float32)
    m = np.float32(2.0**bits)
    mi = np.float32(2.0**integer)
    mf = np.float32(2.0 ** (integer - bits))
    xu = np.where(x <= mi - mf, np.maximum(x, 0), mi - mf).astype(np.float32)
    xq = mi * np.clip(np.round(x * m / mi) / m, 0.0, 1.0 - 1.0 / m)
    return xu + (xq - xu)
