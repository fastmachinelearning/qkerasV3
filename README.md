# QKerasV3: Quantized Deep Learning for Keras 3

[![Build Documentation](https://github.com/fastmachinelearning/qkerasV3/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/fastmachinelearning/qkerasV3/actions/workflows/docs.yml)
[![Build and Test Software](https://github.com/fastmachinelearning/qkerasV3/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/fastmachinelearning/qkerasV3/actions/workflows/ci.yml)
[![Readthedocs](https://app.readthedocs.org/projects/qkerasv3/badge/?version=latest)](https://qkerasv3.readthedocs.io/)
[![Coverage](https://raw.githubusercontent.com/fastmachinelearning/qkerasV3/python-coverage-comment-action-data/badge.svg)](https://github.com/fastmachinelearning/qkerasV3/tree/python-coverage-comment-action-data)

<img src="docs/source/images/logo.svg" alt="QKerasV3 Logo" width="620">

## Installation

```bash
pip install qkeras-v3[jax]          # or [torch], [tensorflow]
```

QKerasV3 does not install a deep-learning framework itself. Install
JAX, PyTorch or TensorFlow (directly or via the extras above). If none
is installed, `import qkeras` issues a `NoBackendWarning` and stops
with an `ImportError` that says what to install. TensorFlow is in maintenance mode since
release 2.22, so using it as backend issues a
`TensorFlowMaintenanceWarning`; JAX or PyTorch are recommended for new
projects.

## Introduction

QKerasV3 is a library for quantization-aware training (QAT) on
[Keras 3](https://keras.io). It provides quantized drop-in replacements
for Keras layers (`QDense`, `QConv2D`, `QLSTM`, ...) and a set of
quantizers (fixed-point, binary, ternary, stochastic, power-of-two), so
that a Keras model can be trained directly at the low numerical
precision it will use on hardware. Models train on the TensorFlow, JAX
or PyTorch backend and can be converted to FPGA/ASIC firmware with
[hls4ml](https://github.com/fastmachinelearning/hls4ml).

QKerasV3 continues [QKeras](https://github.com/google/qkeras), which
only supports Keras 2 (`tf.keras`). It keeps the QKeras API and the
`qkeras` import namespace, so existing models and scripts keep working.
In addition it adds native magnitude pruning (`qkeras.pruning`) and
range analysis for fixed-point bit-widths (`qkeras.range_analysis`).
Select the backend before importing:

```bash
export KERAS_BACKEND=jax   # or torch, tensorflow
```

Without `KERAS_BACKEND` (or a `backend` entry in `~/.keras/keras.json`),
QKerasV3 uses the first installed framework of TensorFlow, JAX and
PyTorch.

QKerasV3 follows the Keras design principles (user friendly, modular
and extensible) and aims to be minimally intrusive of Keras native
functionality.

In order to successfully quantize a model, users need to replace
variable creating layers (Dense, Conv2D, etc) by their counterparts
(QDense, QConv2D, etc), and any layers that perform math operations
need to be quantized afterwards.

## Layers Implemented in QKerasV3

The following matrix tracks multi-backend framework support for quantization-aware training (QAT) layers in `qkerasV3`.

| Layer Name | TensorFlow | JAX | PyTorch | Implementation Notes & Constraints |
| :--- | :---: | :---: | :---: | :--- |
| `QDense` | ✅ | ✅ | ✅ | |
| `QConv1D` | ✅ | ✅ | ✅ | |
| `QConv2D` | ✅ | ✅ | ✅ | |
| `QDepthwiseConv2D` | ✅ | ✅ | ✅ | |
| `QSeparableConv1D` | ✅ | ✅ | ✅ | |
| `QSeparableConv2D` | ✅ | ✅ | ✅ | |
| `QMobileNetSeparableConv2D` | ✅ | ✅ | ✅ | MobileNet-specific; explicitly quantizes activation values immediately after the depthwise step. |
| `QConv1DTranspose` | ✅ | ✅ | ✅ | |
| `QConv2DTranspose` | ✅ | ✅ | ✅ | |
| `QActivation` | ✅ | ✅ | ✅ | |
| `QAdaptiveActivation` | ✅ | ✅ | ✅ | |
| `QAveragePooling2D` | ✅ | ✅ | ⚠️ | Combines `AveragePooling2D` with a `QActivation` layer. PyTorch lacks native asymmetric padding (`padding="same"`) for all shapes. |
| `QBatchNormalization` / `QConv2DBatchnorm` | ⚠️ | ⚠️ | ⚠️ | **Experimental Stage:** Stochastic activation functions often offset its regularization needs. JAX/Torch rely on Keras 3 epoch variable updates. |
| `QOctaveConv2D` | ✅ | ⚠️ | ⚠️ | Multi-frequency feature extraction relies on complex tensor splitting and slicing across backends. |
| `QSimpleRNN` / `QSimpleRNNCell` | ✅ | ✅ | ✅ | |
| `QLSTM` / `QLSTMCell` | ✅ | ✅ | ✅ | |
| `QGRU` / `QGRUCell` | ✅ | ✅ | ✅ | |
| `QBidirectional` | ✅ | ✅ | ✅ | |

**Legend:**
* ✅ **Supported**: Tested and functions smoothly natively across the backend via Keras 3.
* ⚠️ **Partial / Experimental / Conditional**: Functions, but exhibits structural constraints, layout edge cases, or relies on features currently in testing.

It is worth noting that not all functionality is safe at this time to
be used with other high-level operations, such as with layer
wrappers. For example, Bidirectional layer wrappers are used with
RNNs.  If this is required, we encourage users to use quantization
functions invoked as strings instead of the actual functions as a way
through this, but we may change that implementation in the future.

A first attempt to create a safe mechanism in QKeras is the adoption
of QActivation is a wrap-up that provides an encapsulation around the
activation functions so that we can save and restore the network
architecture, and duplicate them using Keras interface, but this
interface has not been fully tested yet.

## Activation Layers Implemented in QKerasV3

The following matrix tracks multi-backend framework support for quantization activation functions in `qkerasV3`.

| Activation Function | TensorFlow | JAX | PyTorch | Implementation Notes & Constraints |
| :--- | :---: | :---: | :---: | :--- |
| `smooth_sigmoid(x)` | ✅ | ✅ | ✅ | |
| `hard_sigmoid(x)` | ✅ | ✅ | ✅ | |
| `binary_sigmoid(x)` | ✅ | ✅ | ✅ | |
| `binary_tanh(x)` | ✅ | ✅ | ✅ | |
| `smooth_tanh(x)` | ✅ | ✅ | ✅ | |
| `hard_tanh(x)` | ✅ | ✅ | ✅ | |
| `quantized_bits(bits=8, integer=0, symmetric=0, keep_negative=1)(x)` | ✅ | ✅ | ✅ | |
| `bernoulli(alpha=1.0)(x)` | ✅ | ✅ | ✅ | |
| `stochastic_ternary(alpha=1.0, threshold=0.33)(x)` | ✅ | ✅ | ✅ | |
| `ternary(alpha=1.0, threshold=0.33)(x)` | ✅ | ✅ | ✅ | |
| `stochastic_binary(alpha=1.0)(x)` | ✅ | ✅ | ✅ | |
| `binary(alpha=1.0)(x)` | ✅ | ✅ | ✅ | |
| `quantized_relu(bits=8, integer=0, use_sigmoid=0, negative_slope=0.0)(x)` | ✅ | ✅ | ✅ | |
| `quantized_ulaw(bits=8, integer=0, symmetric=0, u=255.0)(x)` | ✅ | ✅ | ✅ | |
| `quantized_tanh(bits=8, integer=0, symmetric=0)(x)` | ✅ | ✅ | ✅ | |
| `quantized_po2(bits=8, max_value=-1)(x)` | ✅ | ✅ | ✅ | |
| `quantized_relu_po2(bits=8, max_value=-1)(x)` | ✅ | ✅ | ✅ | |

**Legend:**
* ✅ **Supported**: Tested and functions smoothly natively across the backend via Keras 3.
* ⚠️ **Partial / Experimental / Conditional**: Functions, but exhibits structural constraints, layout edge cases, or relies on features currently in testing.

The stochastic_* functions, bernoulli as well as quantized_relu and
quantized_tanh rely on stochastic versions of the activation
functions. They draw a random number with uniform distribution from
_hard_sigmoid of the input x, and result is based on the expected
value of the activation function. Please refer to the papers if you
want to understand the underlying theory, or the documentation in
qkeras/qlayers.py.

The parameters "bits" specify the number of bits for the quantization,
and "integer" specifies how many bits of "bits" are to the left of the
decimal point. Finally, our experience in training networks with
QSeparableConv2D, both quantized_bits and quantized_tanh that
generates values between [-1, 1), required symmetric versions of the
range in order to properly converge and eliminate the bias.

Every time we use a quantization for weights and bias that can
generate numbers outside the range [-1.0, 1.0], we need to adjust the
*_range to the number. For example, if we have a
quantized_bits(bits=6, integer=2) in a weight of a layer, we need to
set the weight range to 2**2, which is equivalent to Catapult HLS
ac_fixed<6, 3, true>. Similarly, for quantization functions that accept an 
alpha parameter, we need to specify a range of alpha,
and for po2 type of quantizers, we need to specify the range of
max_value.


## Example

Suppose you have the following network.

An example of a very simple network is given below in Keras.


```python
from keras.layers import *

x = x_in = Input(shape)
x = Conv2D(18, (3, 3), name="first_conv2d")(x)
x = Activation("relu")(x)
x = SeparableConv2D(32, (3, 3))(x)
x = Activation("relu")(x)
x = Flatten()(x)
x = Dense(NB_CLASSES)(x)
x = Activation("softmax")(x)
```

You can easily quantize this network as follows:

```python
from keras.layers import *
from qkeras import *

x = x_in = Input(shape)
x = QConv2D(18, (3, 3),
        kernel_quantizer="stochastic_ternary",
        bias_quantizer="ternary", name="first_conv2d")(x)
x = QActivation("quantized_relu(3)")(x)
x = QSeparableConv2D(32, (3, 3),
        depthwise_quantizer=quantized_bits(4, 0, 1),
        pointwise_quantizer=quantized_bits(3, 0, 1),
        bias_quantizer=quantized_bits(3),
        depthwise_activation=quantized_tanh(6, 2, 1))(x)
x = QActivation("quantized_relu(3)")(x)
x = Flatten()(x)
x = QDense(NB_CLASSES,
        kernel_quantizer=quantized_bits(3),
        bias_quantizer=quantized_bits(3))(x)
x = QActivation("quantized_bits(20, 5)")(x)
x = Activation("softmax")(x)
```

The last QActivation is advisable if you want to compare results later on. 
Please find more cases under the directory `tutorials`.


## Automatic quantization (formerly AutoQKeras)

AutoQKeras from the original QKeras is not part of QKerasV3. To search the
per-layer quantization and layer widths of a model automatically, use
[qlearn](https://github.com/makoeppel/qlearn). It rebuilds your Keras model
with QKerasV3 quantizers, trains each candidate with quantization-aware
training, estimates its FPGA resources and returns the Pareto front of
accuracy against resources, ready for hls4ml:

```python
import qlearn

res = qlearn.autoquantize(model, X_train, y_train, flavors=("qkeras",),
                          input_type="ap_fixed<10,3>", n_trials=60)
best = res.best().model      # best.model_ is the trained QKerasV3 model
best.export("hls4ml", "hls4ml_prj/")
```

See [Automatic quantization](https://qkerasv3.readthedocs.io/en/latest/automatic_quantization.html)
for the migration from AutoQKeras and the current limitations.

## QTools
The purpose of QTools is to assist hardware implementation of the quantized
model and model energy consumption estimation. QTools has two functions: data
type map generation and energy consumption estimation.

- Data Type Map Generation:
QTools automatically generate the data type map for weights, bias, multiplier,
adder, etc. of each layer. The data type map includes operation type,
variable size, quantizer type and bits, etc. Input of the QTools is:
1) a given quantized model;
2) a list of input quantizers
for the model. Output of QTools json file that list the data type map of each
layer (stored in qtools_instance._output_dict)
Output methods include: qtools_stats_to_json, which is to output the data type
map to a json file; qtools_stats_print which is to print out the data type map.

- Energy Consumption Estimation:
Another function of QTools is to estimate the model energy consumption in
Pico Joules (pJ). It provides a tool for QKeras users to quickly estimate
energy consumption for memory access and MAC operations in a quantized model
derived from QKeras, especially when comparing power consumption of two models
running on the same device.

As with any high-level model, it should be used with caution when attempting
to estimate the absolute energy consumption of a model for a given technology,
or when attempting to compare different technologies.

This tool also provides a measure for model tuning which needs to consider
both accuracy and model energy consumption. The energy cost provided by this
tool can be integrated into a total loss function which combines energy
cost and accuracy.

- Energy Model:
The best work referenced by the literature on energy consumption was first
computed by Horowitz M.: “1.1 computing’s energy problem (
and what we can do about it)”; IEEE International Solid-State Circuits
Conference Digest of Technical Papers (ISSCC), 2014

In this work, the author attempted to estimate the energy
consumption for accelerators, and for 45 nm process, the data points he
presented has since been used whenever someone wants to compare accelerator
performance. QTools energy consumption on a 45nm process is based on the
data published in this work.

- Examples:
Example of how to generate energy consumption and a data type map can be found in [tutorials/QKerasProfiling.ipynb](tutorials/QKerasProfiling.ipynb).

## Unsupported Keras 3 Layers & Activations

The following features exist in core Keras 3 but currently do not have a quantized equivalent wrapper or implementation in `qkerasV3`.

* **`MultiHeadAttention` / `GroupQueryAttention` (Layer)**
* **`ConvLSTM1D` / `ConvLSTM2D` / `ConvLSTM3D` (Layer)**
* **`LayerNormalization` / `GroupNormalization` / `RMSNormalization` (Layer)**
* **`PReLU` / `ELU` / `LeakyReLU` (Layer)**
* **`AlphaDropout` / `GaussianNoise` / `GaussianDropout` (Layer)**
* **`mish(x)` (Activation)**
* **`swish(x)` / `gelu(x)` (Activation)**
* **`exponential(x)` (Activation)**
* **`silu(x)` (Activation)**

## Running the tests

```bash
pip install -r requirements.txt
pip install -e .
KERAS_BACKEND=tensorflow pytest tests/   # or jax, torch
```

CI runs the full test suite on all three backends with Python 3.11 to 3.14,
including tests that compile QKerasV3 models with hls4ml.

## Linting
We use Ruff for linting (Pyflakes, pycodestyle, pyupgrade, isort, Pylint rules). The config lives in `pyproject.toml`, so you can run it from the project root:

```bash
ruff check --fix .
```

## Contributing and support

Questions, bug reports and feature requests are welcome in the
[issue tracker](https://github.com/fastmachinelearning/qkerasV3/issues).
See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute and how the
project is maintained.

## Experimental code

The `experimental/` directory contains code inherited from QKeras that
is not part of the `qkeras-v3` package, is not tested and is not supported.

## Related Work

QKeras has been implemented based on the work of "B.Moons et al. -
Minimum Energy Quantized Neural Networks", Asilomar Conference on
Signals, Systems and Computers, 2017 and "Zhou, S. et al. -
DoReFa-Net: Training Low Bitwidth Convolutional Neural Networks with
Low Bitwidth Gradients," but the framework should be easily
extensible. The original code from QNN can be found below.

https://github.com/BertMoons/QuantizedNeuralNetworks-Keras-Tensorflow

QKeras extends QNN by providing a richer set of layers (including
SeparableConv2D, DepthwiseConv2D, ternary and stochastic ternary
quantizations), besides some functions to aid the estimation for the
accumulators and conversion between non-quantized to quantized
networks. Finally, our main goal is easy of use, so we attempt to make
QKeras layers a true drop-in replacement for Keras, so that users can
easily exchange non-quantized layers by quantized ones.

## Publications

- Claudionor N. Coelho Jr, Aki Kuusela, Shan Li, Hao Zhuang, Jennifer Ngadiuba, Thea Klaeboe Aarrestad, Vladimir Loncar, Maurizio Pierini, Adrian Alan Pol, Sioni Summers, "Automatic heterogeneous quantization of deep neural networks for low-latency inference on the edge for particle detectors", Nature Machine Intelligence (2021), https://www.nature.com/articles/s42256-021-00356-5

- Claudionor N. Coelho Jr., Aki Kuusela, Hao Zhuang, Thea Aarrestad, Vladimir Loncar, Jennifer Ngadiuba, Maurizio Pierini, Sioni Summers, "Ultra Low-latency, Low-area Inference Accelerators using Heterogeneous Deep Quantization with QKeras and hls4ml", http://arxiv.org/abs/2006.10159v1

- Erwei Wang, James J. Davis, Daniele Moro, Piotr Zielinski, Claudionor Coelho, Satrajit Chatterjee, Peter Y. K. Cheung, George A. Constantinides, "Enabling Binary Neural Network Training on the Edge", https://arxiv.org/abs/2102.04270

### Acknowledgements

Portions of QKeras were derived from QNN.

https://github.com/BertMoons/QuantizedNeuralNetworks-Keras-Tensorflow

Copyright (c) 2017, Bert Moons where it applies

## Fork notice
This repository is a hard fork of the original QKeras project. The upstream project appears unmaintained, so this fork is independently maintained and not affiliated with the original authors or their organizations. The PyPI distribution is published as qkeras-v3 and the import namespace is qkeras. We aim to keep reasonable compatibility while updating dependencies (Keras/TF) and fixing issues; some breaking changes are documented in the CHANGELOG.
Licensed under Apache-2.0. See LICENSE and NOTICE for attribution and details of modifications.
