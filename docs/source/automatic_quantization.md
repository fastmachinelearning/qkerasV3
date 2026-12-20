# Automatic quantization (formerly AutoQKeras)

The original QKeras shipped AutoQKeras, which searched the quantizers of every
layer and the number of filters or units for a given model. AutoQKeras is not
part of QKerasV3. Its job is now done by
[qlearn](https://github.com/makoeppel/qlearn), a separate package for automatic
quantization targeting FPGAs.

qlearn reads the layers of your Keras model and rebuilds it as a QKerasV3
network with its own `quantized_bits` / `quantized_relu` quantizers for every
layer. It searches the bit widths and the layer widths, trains every candidate
with quantization-aware training and estimates its FPGA resources. It then
returns the Pareto front of accuracy against resources, with models ready for
[hls4ml](https://github.com/fastmachinelearning/hls4ml). The same search can
also try [HGQ2](https://github.com/calad0i/HGQ2), and qlearn's quantized
scikit-learn models and conifer trees, on the same task.

## Installation

```bash
pip install "qlearn[qkeras]"
```

The `qkeras` extra installs QKerasV3 with the JAX backend. hls4ml's QKerasV3
converter is needed for the hls4ml export.

## Example

```python
import os

os.environ["KERAS_BACKEND"] = "jax"

import keras
import qlearn

# a float model: only its layers are used, weights and quantizers are ignored
model = keras.Sequential(
    [
        keras.Input((16, 16, 1)),
        keras.layers.Conv2D(8, 3),
        keras.layers.BatchNormalization(),
        keras.layers.ReLU(),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ]
)

res = qlearn.autoquantize(
    model,
    X_train,
    y_train,
    flavors=("qkeras",),  # only QKerasV3
    input_type="ap_fixed<10,3>",  # firmware input type
    n_trials=60,
    nn_epochs=40,
    budget={"dsps": 0},  # optional resource limits: luts, ffs, dsps, latency_cycles
)
print(res.table())  # Pareto front: accuracy vs. estimated resources

best = res.best().model  # most accurate candidate; res.best(luts=...) adds a limit
qmodel = best.model_  # the trained QKerasV3 Keras model
best.verify(X_test)  # hls4ml C++ reproduces the Keras model bit for bit
best.export("hls4ml", "hls4ml_prj/")
```

`NetSpace` sets the ranges that are searched:

```python
from qlearn.nn import NetSpace

space = NetSpace(weight_bits=(2, 8), act_bits=(3, 10), width_factors=(0.5, 1.0, 2.0))
res = qlearn.autoquantize(model, X_train, y_train, flavors=("qkeras",), nn_space=space)
```

## From AutoQKeras to qlearn

| AutoQKeras | qlearn |
|---|---|
| `AutoQKeras(model, metrics, ...)` then `fit(x, y)` | `qlearn.autoquantize(model, X, y, ...)` |
| `quantization_config` (kernel, bias and activation quantizers with their costs) | `NetSpace` ranges for weight bits, activation bits and activation integer bits |
| `limit` (maximum bits per layer type) | the upper ends of the `NetSpace` ranges |
| `blocks` (layer groups with shared settings) | `NetSpace(granularity="layer")` (each layer) or `"model"` (one setting for the whole network) |
| `filter_range` / filter tuning | `NetSpace(width_factors=...)`, a factor per hidden layer |
| `goal` (forgiving factor on energy or bits) | a multi-objective search that returns the Pareto front, with an optional resource `budget` |
| QTools energy estimate | an FPGA resource estimate (EBOPs: weight bits times input bits per multiplication, DSPs for wide weights) |
| `mode` (random, bayesian, hyperband) | optuna's NSGA-II sampler when optuna is installed, random sampling otherwise |

## Current limitations

- Supported layers: `Dense`, `Conv1D`, `Conv2D`, max and average pooling
  (also global), `Flatten`, `BatchNormalization`, and ReLU or linear
  activations. A final softmax or sigmoid is dropped, because the network
  outputs logits. RNNs, separable and depthwise convolutions are not
  searched yet.
- Weights use `quantized_bits` and activations `quantized_relu` or
  `quantized_bits`. Power-of-two, binary, ternary and stochastic quantizers
  are not part of the search.
- A `Conv2D` followed by batch normalization becomes a folded
  `QConv2DBatchnorm`. Any other batch normalization stays a float layer, so
  check the firmware with `verify`.

See qlearn's
[documentation on quantized networks](https://qlearn-automl.readthedocs.io/en/latest/networks.html)
for the details and the cost model.
