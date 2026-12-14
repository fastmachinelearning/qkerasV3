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
"""Bake the parameters of (Q)Keras layers into constant NumPy arrays, exactly
as QKeras computes them at inference, together with their quantization specs.
Shared by the QONNX and LiteRT exporters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._quant import QuantSpec, _np, bake, weight_spec


@dataclass
class Param:
    value: np.ndarray  # quantized (or raw, if unquantized) value, Keras layout
    raw: np.ndarray
    spec: QuantSpec | None  # None -> unquantized float


def _quantizer(layer, attr):
    """Return the internal quantizer object if the user configured one."""
    if not getattr(layer, attr, None):
        return None
    return getattr(layer, attr + "_internal", None)


def param(layer, var_attr: str, q_attr: str | None) -> Param | None:
    v = getattr(layer, var_attr, None)
    if v is None:
        return None
    raw = np.asarray(_np(v), np.float32)
    q = _quantizer(layer, q_attr) if q_attr else None
    if q is None:
        return Param(raw, raw, None)
    wq = bake(q, raw)
    return Param(wq, raw, weight_spec(q, raw, wq))


def mac_params(layer) -> dict[str, Param | None]:
    """Dense / Conv / DepthwiseConv / SeparableConv (+ Q variants)."""
    out: dict[str, Param | None] = {}
    if hasattr(layer, "depthwise_kernel"):
        out["depthwise_kernel"] = param(
            layer, "depthwise_kernel", "depthwise_quantizer"
        )
    if hasattr(layer, "pointwise_kernel"):
        out["pointwise_kernel"] = param(
            layer, "pointwise_kernel", "pointwise_quantizer"
        )
    if "depthwise_kernel" not in out:
        out["kernel"] = param(layer, "kernel", "kernel_quantizer")
    out["bias"] = (
        param(layer, "bias", "bias_quantizer")
        if getattr(layer, "use_bias", False)
        else None
    )
    return out


@dataclass
class BNParams:
    gamma: np.ndarray | None
    beta: np.ndarray | None
    mean: np.ndarray
    var: np.ndarray
    epsilon: float
    axis: int
    inv: np.ndarray  # scale applied at inference
    off: np.ndarray
    quantized: bool  # QBatchNormalization with any quantizer
    # "affine":   y = x * inv + off           (TensorFlow, JAX, QBatchNormalization)
    # "centered": y = (x - mean) * inv + off  (PyTorch backend; off == beta)
    form: str = "affine"


def bn_params(layer) -> BNParams:
    """Compute BN inference constants with the *same op sequence* as the
    reference implementation, evaluated eagerly with keras.ops so that
    LiteRT reproduces the reference float32 values bit-for-bit."""
    import keras
    from keras import ops

    is_q = type(layer).__name__ == "QBatchNormalization"

    def get(var_attr, q_attr):
        v = getattr(layer, var_attr, None)
        if v is None:
            return None
        raw = np.asarray(_np(v), np.float32)
        if is_q:
            q = _quantizer(layer, q_attr)
            if q is not None:
                return bake(q, raw)
        return raw

    gamma = get("gamma", "gamma_quantizer") if layer.scale else None
    beta = get("beta", "beta_quantizer") if layer.center else None
    mean = get("moving_mean", "mean_quantizer")
    var = get("moving_variance", "variance_quantizer")
    eps = float(layer.epsilon)
    quantized = is_q and any(
        getattr(layer, a, None)
        for a in (
            "gamma_quantizer",
            "beta_quantizer",
            "mean_quantizer",
            "variance_quantizer",
            "inverse_quantizer",
        )
    )

    backend = keras.backend.backend()
    form = "affine"
    if is_q:
        # qkeras: inv = q_inv(gamma / sqrt(var + eps)); off = beta - mean * inv
        inv = 1 / ops.sqrt(ops.convert_to_tensor(var) + eps)
        if gamma is not None:
            inv = inv * ops.convert_to_tensor(gamma)
        iq = getattr(layer, "inverse_quantizer_internal", None)
        if iq is not None:
            inv = iq(inv)
        inv_np = np.asarray(ops.convert_to_numpy(inv), np.float32)
        if beta is not None:
            off = ops.convert_to_tensor(beta) - ops.convert_to_tensor(mean) * inv
        else:
            off = -ops.convert_to_tensor(mean) * inv
        off_np = np.asarray(ops.convert_to_numpy(off), np.float32)
    else:
        # Same op sequence as the backend's ops.batch_normalization:
        #   tensorflow / jax : inv = rsqrt(var+eps)*gamma ; x*inv + (beta - mean*inv)
        #   torch            : (x - mean) * (rsqrt(var+eps)*gamma) + beta
        inv = ops.rsqrt(ops.convert_to_tensor(var) + eps)
        if gamma is not None:
            inv = inv * ops.convert_to_tensor(gamma)
        inv_np = np.asarray(ops.convert_to_numpy(inv), np.float32)
        if backend == "torch":
            form = "centered"
            off_np = beta if beta is not None else np.zeros_like(mean)
        else:
            m = ops.convert_to_tensor(mean)
            off = (
                (ops.convert_to_tensor(beta) - m * inv)
                if beta is not None
                else (-m * inv)
            )
            off_np = np.asarray(ops.convert_to_numpy(off), np.float32)

    axis = layer.axis if isinstance(layer.axis, int) else layer.axis[0]
    return BNParams(gamma, beta, mean, var, eps, axis, inv_np, off_np, quantized, form)
