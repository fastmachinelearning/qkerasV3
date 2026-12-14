# Exporting to QONNX and LiteRT

`qkeras.export` converts QKerasV3 models into deployable formats:

| function | output | backends |
|---|---|---|
| `to_qonnx(model, path)` | QONNX (`Quant` / `BipolarQuant` nodes): FINN, hls4ml, QONNX tools | all |
| `to_litert(model, path)` | LiteRT `.tflite`, **bit-exact** float32 graph | TensorFlow |
| `to_litert(model, path, mode="int8", representative_data=...)` | full-integer LiteRT for NPUs (approximate) | TensorFlow |

```bash
pip install "qkeras-v3[export]"   # onnx<1.21, onnxruntime, qonnx, ai-edge-litert
```

```python
from qkeras.export import (to_qonnx, to_litert, compare_litert, compare_qonnx,
                           exactness_report)

mw  = to_qonnx(model, "model.onnx")
tfl = to_litert(model, "model.tflite")

print(compare_litert(model, tfl, x))         # [auto] 256 samples: out0: bit-exact=100.0000% ...
print(compare_litert(model, tfl, x, resolver="ref"))   # reference kernels instead of XNNPACK
print(compare_qonnx(model, mw, x[:32]))
print(exactness_report(model))
```

Command line (the same as `python -m qkeras.export`):

```bash
qkeras-export litert model.keras -o model.tflite --verify 256
qkeras-export qonnx  model.keras -o model.onnx  --verify 32 [--io-layout onnx]
qkeras-export report model.keras
qkeras-export zoo export kws_ds_cnn --w-bits 4 --a-bits 4 --out zoo/ --verify 64
```

LiteRT export needs the TensorFlow backend. A model trained with JAX or
PyTorch can be saved (`model.save("m.keras")`) and converted with the CLI, which
always runs with TensorFlow. `to_qonnx` works on every backend.

## How the LiteRT export stays bit-exact

* **Rounding.** QKeras rounds with `keras.ops.round` (round-half-to-even), and
  so does TFLite `ROUND`. The exporter traces the QKeras quantizer objects
  themselves, so the LiteRT graph runs the same IEEE-754 op sequence. That
  includes the straight-through form `x + (xq - x)`, which differs slightly from
  a clean clip when inputs are far out of range.
* **Weights.** Weight and bias quantizers (including per-channel `auto_po2`
  scales) are evaluated once and stored as constants.
* **BatchNorm.** The TFLite converter folds `Mul`/`Add` into the preceding
  `CONV_2D`/`FULLY_CONNECTED`, which changes rounding. BN is kept as
  `x * inv + off`, with constants computed by the same ops as the backend's
  `ops.batch_normalization`, behind a no-op `MAXIMUM(x, -inf)` barrier.
* **Accumulation order.** XNNPACK, the reference kernels and Keras sum in
  different orders. This is harmless when inputs and weights lie on power-of-two
  grids and the accumulator stays below 2^24 LSBs. `exactness_report()`
  certifies this per layer from the actual weights
  (`max|x| * max_c sum|w_c| + max|b|`).

To get a certified model:

* quantize the input with `QActivation(quantized_bits(...))`;
* use power-of-two weight scales (`alpha=1`, or the kernel default `auto_po2`);
* re-quantize both branches before an `Add`;
* average with a power-of-two divisor or use an `average_quantizer`.

Float ops after the last quantizer (e.g. `Softmax`) are only accurate to a few ulp.
Exact mode stores float32 weights (about 4x the size of int8) and runs on the
CPU/XNNPACK path. `mode="int8"` targets NPUs, but TFLite's requantization
rounding differs from QKeras.

## QONNX mapping

| QKeras | QONNX |
|---|---|
| `quantized_bits(b, i, symmetric, keep_negative, alpha=None/number)` | `Quant(scale=2^i/2^(b-keep_negative), zeropt=0, bitwidth=b, signed=keep_negative, narrow=symmetric, rounding_mode="ROUND")` (+ `Mul(alpha)` if alpha≠1) |
| kernel `quantized_bits(..., alpha="auto_po2")` | `Quant` with per-channel scale, `narrow=1`, `rounding_mode="HALF_UP"` |
| `quantized_relu(b, i)` | `Relu` + unsigned `Quant` |
| `binary` / `ternary` | `BipolarQuant` / 2-bit narrow `Quant` |
| `quantized_po2` weights | exact float constant (no integer grid) |

Every weight `Quant` is checked to reproduce the QKeras weights exactly
(`strict=True`). By default BatchNorm becomes `Mul`/`Add` with the exact
inference constants and the I/O stays channels-last (`io_layout="keras"`).
The graph uses NCHW internally, as ONNX `Conv` requires.

Presets:

* `preset="finn"`: NCHW I/O, native `BatchNormalization`.
* `preset="hls4ml"`: like `finn`, and QKeras' quantized global average becomes
  `GlobalAveragePool`·(area·q(1/area)). That is not float-bit-exact when the
  area isn't a power of two. Run
  `qonnx.transformation.channels_last.ConvertToChannelsLastAndClean(make_input_channels_last=True)`
  before handing the model to hls4ml.

## Supported layers

Dense, Conv1D/2D, DepthwiseConv2D, SeparableConv1D/2D (Q and plain variants),
(Q)BatchNormalization, QActivation/Activation, ReLU, LeakyReLU, Softmax,
max/average pooling (incl. `QAveragePooling2D`), global pooling (incl.
`QGlobalAveragePooling2D`), Flatten, Reshape, Add/Subtract/Multiply/Maximum/
Minimum/Average/Concatenate, ZeroPadding1D/2D, UpSampling2D (nearest), Dropout
layers and nested functional models.

Not supported yet: recurrent layers, `quantized_tanh`/`quantized_sigmoid`,
data-dependent `alpha="auto"` activations, `qnoise_factor != 1`, and the folded
`Q*Batchnorm` layers.
