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
"""Verification utilities: run exported models and compare them to QKeras,
plus a static per-layer certificate of when float32 MACs are exact."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._graph import mro_names, walk
from ._params import mac_params
from ._quant import UnsupportedQuantizerError, activation_spec, is_qkeras_quantizer


# ---------------------------------------------------------------------------
# reference
# ---------------------------------------------------------------------------
def keras_reference(model, x, batch_size: int = 256):
    """QKeras inference (eager, training=False), batched, as a list of arrays."""
    import keras

    xs = x if isinstance(x, (list, tuple)) else [x]
    n = xs[0].shape[0]
    outs = None
    for i in range(0, n, batch_size):
        r = model(
            [v[i : i + batch_size] for v in xs]
            if len(xs) > 1
            else xs[0][i : i + batch_size],
            training=False,
        )
        r = r if isinstance(r, (list, tuple)) else [r]
        r = [np.asarray(keras.ops.convert_to_numpy(t)) for t in r]
        outs = [[] for _ in r] if outs is None else outs
        for o, t in zip(outs, r):
            o.append(t)
    return [np.concatenate(o) for o in outs]


@dataclass
class Comparison:
    bit_exact: list[float]  # fraction of bit-identical elements per output
    max_abs: list[float]
    max_ulp: list[int]
    n_samples: int
    resolver: str = ""

    @property
    def exact(self) -> bool:
        return all(b == 1.0 for b in self.bit_exact)

    def __str__(self):
        parts = [
            f"out{i}: bit-exact={b:.4%} max|d|={m:.3g} max_ulp={u}"
            for i, (b, m, u) in enumerate(
                zip(self.bit_exact, self.max_abs, self.max_ulp)
            )
        ]
        tag = f"[{self.resolver}] " if self.resolver else ""
        return f"{tag}{self.n_samples} samples: " + "; ".join(parts)


def _ulp(a, b):
    a = np.ascontiguousarray(a, np.float32).view(np.int32).astype(np.int64)
    b = np.ascontiguousarray(b, np.float32).view(np.int32).astype(np.int64)
    a = np.where(a < 0, -(a & 0x7FFFFFFF), a)
    b = np.where(b < 0, -(b & 0x7FFFFFFF), b)
    return int(np.max(np.abs(a - b))) if a.size else 0


def _compare(ref, got, resolver=""):
    be, ma, mu = [], [], []
    for r_in, g_in in zip(ref, got):
        r = np.asarray(r_in, np.float32)
        g = np.asarray(g_in, np.float32).reshape(r.shape)
        be.append(float(np.mean(r.view(np.int32) == g.view(np.int32))))
        ma.append(float(np.max(np.abs(r - g))) if r.size else 0.0)
        mu.append(_ulp(r, g))
    return Comparison(be, ma, mu, len(ref[0]), resolver)


# ---------------------------------------------------------------------------
# LiteRT
# ---------------------------------------------------------------------------
def run_litert(tflite, x, resolver: str = "auto", num_threads: int = 1):
    """Run a .tflite (path or bytes) sample-by-sample (or batch-by-batch).

    resolver: "auto" (default kernels incl. XNNPACK) or "ref" (reference kernels)."""
    try:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
    except ImportError:  # pragma: no cover
        from tensorflow.lite.python.interpreter import Interpreter, OpResolverType
    rt = {"auto": OpResolverType.AUTO, "ref": OpResolverType.BUILTIN_REF}[resolver]
    kw = (
        {"model_content": tflite}
        if isinstance(tflite, (bytes, bytearray))
        else {"model_path": str(tflite)}
    )
    it = Interpreter(**kw, experimental_op_resolver_type=rt, num_threads=num_threads)
    it.allocate_tensors()
    ind = it.get_input_details()
    outd = it.get_output_details()
    xs = x if isinstance(x, (list, tuple)) else [x]
    bs = ind[0]["shape"][0] if ind[0]["shape"][0] > 0 else xs[0].shape[0]
    n = xs[0].shape[0]
    # match inputs by name where possible
    order = list(range(len(ind)))
    outs = [[] for _ in outd]
    for i in range(0, n, bs):
        for d, v in zip([ind[j] for j in order], xs):
            a = v[i : i + bs]
            if d["dtype"] != np.float32:
                s, z = d["quantization"]
                a = np.clip(
                    np.round(a / s + z),
                    np.iinfo(d["dtype"]).min,
                    np.iinfo(d["dtype"]).max,
                )
            it.set_tensor(d["index"], a.astype(d["dtype"]))
        it.invoke()
        for o, d in zip(outs, outd):
            t = it.get_tensor(d["index"])
            if d["dtype"] != np.float32:
                s, z = d["quantization"]
                t = (t.astype(np.float32) - z) * s
            o.append(t.copy())
    res = [np.concatenate(o) for o in outs]
    # LiteRT may reorder outputs; sort by name index "StatefulPartitionedCall:k"
    names = [d["name"] for d in outd]
    try:
        idx = [int(nm.rsplit(":", 1)[1]) if ":" in nm else 0 for nm in names]
        res = [r for _, r in sorted(zip(idx, res), key=lambda t: t[0])]
    except ValueError:
        pass
    return res


def compare_litert(model, tflite, x, resolver: str = "auto", ref=None) -> Comparison:
    ref = keras_reference(model, x) if ref is None else ref
    got = run_litert(tflite, x, resolver=resolver)
    if len(got) > 1:  # match outputs by shape when the converter reordered them
        got = _match_by_shape(ref, got)
    return _compare(ref, got, resolver)


def _match_by_shape(ref, got):
    out, pool = [], list(got)
    for r in ref:
        for j, g in enumerate(pool):
            if g.shape == r.shape:
                out.append(pool.pop(j))
                break
    return out if len(out) == len(ref) else got


# ---------------------------------------------------------------------------
# QONNX
# ---------------------------------------------------------------------------
def run_qonnx(model_wrapper, x):
    from qonnx.core.onnx_exec import execute_onnx

    mw = model_wrapper
    xs = x if isinstance(x, (list, tuple)) else [x]
    inames = [i.name for i in mw.graph.input]
    onames = [o.name for o in mw.graph.output]
    bdim = mw.get_tensor_shape(inames[0])[0]
    bs = bdim if isinstance(bdim, int) and bdim > 0 else xs[0].shape[0]
    outs = [[] for _ in onames]
    for i in range(0, xs[0].shape[0], bs):
        r = execute_onnx(
            mw, {n: v[i : i + bs].astype(np.float32) for n, v in zip(inames, xs)}
        )
        for o, n in zip(outs, onames):
            o.append(r[n])
    return [np.concatenate(o) for o in outs]


def compare_qonnx(model, model_wrapper, x, ref=None) -> Comparison:
    ref = keras_reference(model, x) if ref is None else ref
    return _compare(ref, run_qonnx(model_wrapper, x), "qonnx")


# ---------------------------------------------------------------------------
# static exactness certificate
# ---------------------------------------------------------------------------
@dataclass
class _Grid:
    step: float | None  # power-of-two LSB, None -> arbitrary float
    max_abs: float


@dataclass
class LayerCert:
    layer: str
    kind: str
    exact: bool
    acc_bits: float | None = None
    reason: str = ""


@dataclass
class ExactnessReport:
    layers: list[LayerCert] = field(default_factory=list)

    @property
    def certified(self) -> bool:
        return all(c.exact for c in self.layers)

    def __str__(self):
        lines = ["layer                          kind        exact  acc_bits  note"]
        for c in self.layers:
            ab = f"{c.acc_bits:5.1f}" if c.acc_bits is not None else "   - "
            lines.append(
                f"{c.layer[:30]:30s} {c.kind[:11]:11s} "
                f"{'yes' if c.exact else 'NO ':5s}  {ab}     {c.reason}"
            )
        lines.append(
            "=> all MACs certified exact"
            if self.certified
            else "=> some MACs are not certified "
            "(results are usually still exact; check empirically)"
        )
        return "\n".join(lines)


def _po2(v) -> bool:
    v = np.asarray(v, np.float64)
    e = np.log2(v[v > 0]) if np.any(v > 0) else np.array([0.0])
    return bool(np.all(e == np.round(e)))


def _act_grid(act, g_in: _Grid) -> _Grid:
    if act is None:
        return g_in
    if is_qkeras_quantizer(act):
        try:
            s = activation_spec(act)
        except UnsupportedQuantizerError:
            return _Grid(None, np.inf)
        step = np.max(s.effective_step())
        if not s.is_po2 or np.size(s.effective_step()) > 1:
            return _Grid(None, s.max_abs())
        return _Grid(float(step), s.max_abs())
    name = getattr(act, "__name__", "")
    if name in ("linear", "relu"):
        return g_in
    return _Grid(None, np.inf)


def exactness_report(model) -> ExactnessReport:
    """For every MAC layer, decide whether float32 accumulation is provably
    order-independent (=> any LiteRT/ONNX kernel gives QKeras' exact result).

    A MAC is certified when its input and weights lie on power-of-two grids and
    max|acc| / (lsb_in * lsb_w) < 2**24, using the actual weights
    (bound = max|x| * max_c sum|w_c| + max|b|)."""
    g = walk(model)
    grid: dict[str, _Grid] = {k: _Grid(None, np.inf) for k in g.inputs}
    rep = ExactnessReport()
    for n in g.nodes:
        L = n.layer
        names = set(mro_names(L))
        gi = [grid.get(k, _Grid(None, np.inf)) for k in n.inputs]
        out = _Grid(None, np.inf)
        if names & {
            "Dense",
            "Conv1D",
            "Conv2D",
            "DepthwiseConv1D",
            "DepthwiseConv2D",
            "SeparableConv1D",
            "SeparableConv2D",
        }:
            p = mac_params(L)
            ws = [
                p[k]
                for k in ("kernel", "depthwise_kernel", "pointwise_kernel")
                if p.get(k) is not None
            ]
            reason, ok, acc_bits = "", True, None
            x = gi[0]
            if x.step is None:
                ok, reason = (
                    False,
                    "input not on a power-of-two grid (add a QActivation before it)",
                )
            lsb_w = []
            for w in ws:
                nz = np.abs(w.value[w.value != 0])
                if w.spec is None or w.spec.kind == "const":
                    if nz.size and _po2(np.min(nz)):
                        lsb = float(2.0 ** np.floor(np.log2(np.min(nz))))
                        # check all weights are multiples of lsb
                        if not np.all(np.mod(w.value / lsb, 1) == 0):
                            ok, reason = False, "unquantized weights"
                        lsb_w.append(lsb)
                    else:
                        ok, reason = False, "unquantized weights"
                        lsb_w.append(None)
                else:
                    st = w.spec.effective_step()
                    if not w.spec.is_po2:
                        ok, reason = (
                            False,
                            f"non power-of-two weight scale ({w.spec.name})",
                        )
                        lsb_w.append(None)
                    else:
                        lsb_w.append(float(np.min(st)))
            if ok:
                lsb = x.step
                amax = x.max_abs
                for w, lw in zip(ws, lsb_w):
                    kv = (
                        w.value.reshape(-1, w.value.shape[-1])
                        if w.value.ndim > 1
                        else w.value[:, None]
                    )
                    if "depthwise_kernel" in p and w is p.get("depthwise_kernel"):
                        kv = w.value.reshape(-1, int(np.prod(w.value.shape[-2:])))
                    amax = amax * float(np.max(np.sum(np.abs(kv), axis=0)))
                    lsb = lsb * lw
                b = p.get("bias")
                if b is not None:
                    amax += float(np.max(np.abs(b.value)))
                    if b.value.size and not np.all(np.mod(b.value / lsb, 1) == 0):
                        ok, reason = False, "bias not on the accumulator grid"
                acc_bits = float(np.log2(max(amax / lsb, 1)))
                if acc_bits >= 24:
                    ok, reason = (
                        False,
                        f"accumulator may exceed 2^24 LSB ({acc_bits:.1f} bits)",
                    )
                out = _Grid(lsb, amax) if ok else _Grid(None, amax)
            rep.layers.append(LayerCert(L.name, type(L).__name__, ok, acc_bits, reason))
            out = _act_grid(L.activation, out)
        elif "BatchNormalization" in names:
            out = _Grid(None, np.inf)
        elif names & {"QActivation", "Activation"}:
            out = _act_grid(L.activation, gi[0])
        elif names & {
            "MaxPooling1D",
            "MaxPooling2D",
            "GlobalMaxPooling1D",
            "GlobalMaxPooling2D",
            "Flatten",
            "Reshape",
            "Dropout",
            "ZeroPadding1D",
            "ZeroPadding2D",
            "UpSampling2D",
            "ReLU",
            "Permute",
            "Cropping2D",
            "SpatialDropout2D",
        }:
            out = gi[0]
        elif names & {"Add", "Subtract", "Concatenate", "Maximum", "Minimum"}:
            if all(x.step is not None for x in gi):
                st = min(x.step for x in gi)
                mx = (
                    sum(x.max_abs for x in gi)
                    if names & {"Add", "Subtract"}
                    else max(x.max_abs for x in gi)
                )
                out = _Grid(st, mx)
        elif names & {
            "AveragePooling1D",
            "AveragePooling2D",
            "GlobalAveragePooling1D",
            "GlobalAveragePooling2D",
        }:
            # exact iff the window sum is exact and the divisor is a power of two
            glob = bool(names & {"GlobalAveragePooling1D", "GlobalAveragePooling2D"})
            area = (
                float(np.prod(n.in_shapes[0][1:-1]))
                if glob
                else float(np.prod(L.pool_size))
            )
            valid = glob or L.padding == "valid"
            aq = (
                getattr(L, "average_quantizer_internal", None)
                if getattr(L, "average_quantizer", None)
                else None
            )
            if aq is not None:
                import keras

                f = float(
                    keras.ops.convert_to_numpy(
                        aq(keras.ops.convert_to_tensor(np.float32(1.0 / area)))
                    )
                )
            else:
                f = 1.0 / area
            x = gi[0]
            if (
                x.step is not None
                and valid
                and _po2([area])
                and f > 0
                and _po2([f])
                and x.max_abs * area / x.step < 2**24
            ):
                out = _Grid(x.step * f, x.max_abs * area * f)
            else:
                out = _Grid(None, x.max_abs * area * f)
            out = _act_grid(getattr(L, "activation", None), out)
        for k in n.outputs:
            grid[k] = out
    return rep
