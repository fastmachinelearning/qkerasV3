---
title: 'QKerasV3: Multi-backend quantization-aware training for Keras 3 with an FPGA deployment path'
tags:
  - Python
  - Keras
  - quantization
  - quantization-aware training
  - FPGA
  - hls4ml
  - edge computing
  - high-energy physics
authors:
  - name: Marius Snella Köppel
    orcid: 0000-0000-0000-0000 # TODO
    corresponding: true
    affiliation: 1
  - name: Niklas Firle
    orcid: 0000-0000-0000-0000 # TODO
    affiliation: 2
  - name: Mattia Cerrato
    orcid: 0000-0000-0000-0000 # TODO
    affiliation: 2
affiliations:
  - name: ETH Zurich, Switzerland
    index: 1
    ror: 05a28rw58
  - name: Johannes Gutenberg University Mainz, Germany
    index: 2
    ror: 023b0x485
date: 16 December 2026
bibliography: paper.bib
---

# Summary

Neural networks that run inside scientific instruments, for example in the
trigger systems of particle-physics experiments, must produce a decision within
microseconds while fitting into the limited logic of a field-programmable gate
array (FPGA). A common way to meet these constraints is to represent weights and
activations with very few bits. If the network is trained with full-precision
numbers and rounded afterwards, accuracy often collapses below about eight bits.
Quantization-aware training (QAT) avoids this by simulating the low-precision
arithmetic during training, so the network learns parameters that work at the
target precision.

QKerasV3 is a Python library for QAT built on Keras 3 [@chollet2015keras]. It
provides quantized drop-in replacements for common Keras layers (`QDense`,
`QConv1D/2D`, depthwise and separable convolutions, transposed convolutions,
`QSimpleRNN`, `QLSTM`, `QGRU`, `QBidirectional`) together with a family of
quantizers (fixed-point, binary, ternary, stochastic, power-of-two and
$\mu$-law). Because it is written against the backend-agnostic Keras 3
operations API, the same model definition trains on TensorFlow
[@abadi2016tensorflow], JAX [@jax2018github] or PyTorch [@paszke2019pytorch].
Trained models can be converted to firmware with hls4ml
[@duarte2018fast; @fahim2021hls4ml], or exported to the QONNX format
[@pappalardo2022qonnx] and to LiteRT for deployment on other hardware.
QKerasV3 is a hard fork of the QKeras project [@coelho2021automatic], which is
not compatible with Keras 3 and is no longer maintained. It keeps the QKeras
public API and `qkeras` import namespace so that existing models and scripts
continue to work.

# Statement of need

QKeras became the standard Keras-based QAT tool in the fast-machine-learning
community because it is tightly integrated with hls4ml, which translates
quantized Keras models into high-level synthesis code for FPGAs and ASICs
[@coelho2021automatic; @coelho2020ultra]. Keras 3 changed the operations API,
the layer and serialization model, and made TensorFlow one of several
backends. QKeras depends on TensorFlow 2 internals and on `tf.keras`, so its
models cannot be built, saved or loaded with Keras 3, and its pruning workflow
relies on the TensorFlow Model Optimization Toolkit, which does not support
Keras 3. At the same time, the original QKeras repository stopped receiving
updates, so research groups that rely on the QKeras-to-hls4ml flow were left
without a maintained path. The pressure to move has since become acute: with
release 2.22 in December 2026, Google moved TensorFlow into maintenance mode,
limited to critical bug fixes and dependency updates, and points new work to
Keras 3, JAX and LiteRT [@tensorflow2026v222]. A QAT library that is tied to
TensorFlow 2 and `tf.keras` therefore has no long-term future. With the
support of the Fast Machine Learning (FastML) community, QKeras users are now
migrating their models to QKerasV3.

QKerasV3 is aimed at researchers who need bit-accurate, low-latency inference
on FPGAs and other custom hardware, in particular in high-energy physics, and
who want to use current Keras, Python and accelerator software without
rewriting their models. It provides (i) QKeras-compatible layers and quantizers
on Keras 3, (ii) training on any Keras 3 backend, (iii) native magnitude
pruning without TensorFlow-specific dependencies, (iv) a range-analysis tool
that sizes the integer part of each fixed-point quantizer from observed
values, (v) QTools, which produces per-layer data-type maps and
energy estimates for hardware design, and (vi) exporters to QONNX and LiteRT
with built-in numerical verification.

# State of the field

Several open-source QAT libraries exist. Brevitas [@brevitas] is the main
PyTorch library and targets the FINN compiler [@umuroglu2017finn] through the
QONNX format [@pappalardo2022qonnx]. Larq [@geiger2020larq] focuses on binarized
networks for TensorFlow/Keras 2. HGQ and its successor HGQ2 [@sun2024hgq] learn a
bit-width per weight and per activation by gradient descent and target hls4ml.
HGQ2 includes a QKeras compatibility layer, but its documentation describes it
as a minimal subset intended for compatibility, not new work. The built-in
quantization of Keras 3 is aimed at post-training compression for inference on
standard accelerators and does not offer arbitrary fixed-point formats.

QKeras was the most widely used QAT library in the fast-machine-learning
community, and a large body of published models, tutorials and hls4ml
conversion code is written against its API. We chose to continue it instead of
contributing to one of the projects above because of this user base, because
its fixed-point semantics (`quantized_bits(bits, integer, ...)`) map one-to-one
onto the `ap_fixed` types used by hls4ml, and because none of the alternatives
offers that API on Keras 3. Contributing the port upstream was not possible:
the original repository stopped receiving updates after June 2025. The work
was therefore carried out as an independently maintained hard fork under the
FastML organization, with attribution to the original authors.

# Software design

**Backend independence.** All layer and quantizer code was ported from
TensorFlow calls to `keras.ops`. Where Keras 3 offers no portable equivalent
(for example bias addition with `channels_first` data, or recognizing tensor
types of all backends in nested structures), small helpers in
`qkeras/ops_portable.py` provide one. TensorFlow is imported only optionally
for these helpers. The trade-off is that some operations, such as asymmetric
`same` padding in average pooling on PyTorch, depend on what each backend can
express, and these limits are listed in a support matrix in the documentation.

**Serialization and safety.** Quantizers can be specified as strings (e.g.
`"quantized_relu(3)"`) for compatibility with QKeras. Instead of evaluating
these strings, a restricted parser (`safe_eval.py`) and a quantizer registry
(`quantizer_registry.py`, `registry.py`) rebuild the objects, which also
provides the custom-object registration that Keras 3 needs to save and load
models. Quantizer parameters (bit-widths, rounding and saturation settings) are
checked when the object is constructed, so invalid configurations fail early
instead of during hardware conversion.

**Pruning.** Because the TensorFlow Model Optimization Toolkit does not support
Keras 3, `qkeras.pruning` implements magnitude pruning natively, with constant
and polynomial-decay schedules [@zhu2017prune]. A pruning mask is applied
before the kernel quantizer, so a layer computes `quantizer(kernel * mask)` and
pruned weights are exactly zero in the quantized model. Masks are updated by a
callback between training steps rather than inside the compiled step, which
keeps the step free of backend-specific state handling at the cost of mask
updates at step granularity. `prune_low_magnitude` and `strip_pruning` mirror
the API that QKeras users already know.

**Range analysis.** `qkeras.range_analysis` records the input of every
fixed-point quantizer (inputs, not outputs, because a quantizer clips and would
hide overflow) and selects the smallest integer width that holds the observed
range plus optional headroom. Two policies keep either the fractional width or
the total width fixed. Calibration is repeated until no quantizer changes,
because sizing one quantizer from values already clipped upstream would
under-estimate its range.

**Export.** `qkeras.export` converts trained models to QONNX, using `Quant`
and `BipolarQuant` nodes that FINN, hls4ml and the QONNX tools can read, and to
LiteRT `.tflite` files, either as a float32 graph that reproduces the QKeras
quantizers bit-exactly or as a full-integer model for NPUs. The LiteRT exporter
traces the QKeras quantizer objects themselves, so the exported graph uses the
same rounding (round-half-to-even) and operation sequence as training, and it
keeps batch normalization unfolded to avoid rounding changes introduced by the
converter. Verification functions compare the exported model with the Keras
model on sample data, and an exactness report certifies, per layer, whether
accumulation order can change the result. QONNX export works on every
backend; LiteRT export requires TensorFlow, and models trained with JAX or
PyTorch are converted from their saved `.keras` file through a command-line
tool.

**Hardware estimation.** QTools derives a data-type map for weights, biases,
multipliers and accumulators of each layer and estimates energy for memory
access and multiply-accumulate operations from the 45 nm data of
@horowitz2014computing, following the minimum-energy design approach of
@moons2017minimum.

**Testing.** The test suite (about 40 modules) runs in continuous integration
for every combination of the three backends and Python 3.11 to 3.14, includes
tests that compile QKerasV3 models with hls4ml, and reports combined coverage.

# Research impact statement

QKerasV3 restores a working QKeras-to-hls4ml path on Keras 3. In a
contribution to the Fast Machine Learning for Science Conference 2026, we
showed that HLS designs generated from QKerasV3 models on representative
high-energy-physics datasets match the legacy Keras 2 flow in latency,
resource use and numerical accuracy within expected tolerances
[@koeppel2026fastml].

QKerasV3 is fully supported by the Fast Machine Learning (FastML)
collaboration and is developed in its GitHub organization alongside hls4ml.
It is integrated into hls4ml as the supported QKeras frontend for Keras 3:
hls4ml provides a dedicated conversion handler for QKerasV3 layers, an
installation extra (`pip install hls4ml[qkeras-v3]`), and QKerasV3 conversion
tests in its continuous integration. Its documentation lists QKeras-v3,
together with HGQ2, as a supported quantized Keras 3 frontend, covering fully
connected, convolutional, recurrent, GarNet and Einsum layers. The original
QKeras frontend in hls4ml remains limited to Keras 2. Any hls4ml user who
trains quantized Keras 3 models with the QKeras API therefore depends on
QKerasV3. The package is published on PyPI as `qkeras-v3`
(current release 1.3.0).

QKerasV3 is also used beyond high-energy physics. The Fluxa models
[@fluxa2026] are probabilistic time-series foundation models with 6,000
(Fluxa-6K) and 29,984 (Fluxa-30K) parameters, pretrained on synthetic series
and 17 public datasets and trained to 6-bit weights with QKerasV3's
quantization-aware training. They run entirely inside a Cologne Chip GateMate
CCGM1A1 FPGA without DSP blocks, as a sequential tensor engine next to a
RISC-V soft core, producing a 64-step forecast in 29 ms (Fluxa-6K) and 149 ms
(Fluxa-30K) at 14 MHz. These timings come from the engine's instruction-level
simulator, which is bit-exact with the Verilog RTL.

<!-- TODO (required by JOSS, must be concrete and verifiable):
  - Name the experiments/groups that use QKerasV3 in research workflows
    (e.g. trigger or detector-readout studies), with links or citations.
  - Cite any publication or preprint that used QKerasV3.
  - PyPI download numbers or non-author issues/PRs, if meaningful. -->

# AI usage disclosure

Claude Opus 5.5 (Anthropic) was used in December 2026 to draft the text of this
paper from the repository contents and author-provided material. All authors
reviewed, edited and verified the text and the references.
<!-- TODO: state whether and how AI tools (name, version) were used for code,
tests or documentation in the repository, and confirm that the authors
reviewed and validated that output and made the core design decisions. If no
AI was used for the software, say so explicitly. -->

# Conflict of interest

The authors declare no competing interests. <!-- TODO: confirm -->

# Acknowledgements

QKerasV3 is derived from QKeras, originally developed by Claudionor N. Coelho
Jr., Hao Zhuang, Shan Li and many other contributors, which in turn includes
code derived from the QNN library by Bert Moons. We thank the hls4ml developers
and the Fast Machine Learning community for feedback, and all contributors to
the repository.
<!-- TODO: list all funding sources (grant numbers) and state whether the
funders had any role in the work. If there was no specific funding, say so. -->

# References
