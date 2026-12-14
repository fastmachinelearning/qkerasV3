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
"""Export QKerasV3 models to QONNX and (bit-exact) LiteRT.

>>> from qkeras.export import to_qonnx, to_litert, compare_litert
>>> to_qonnx(model, "model.onnx")
>>> tfl = to_litert(model, "model.tflite")      # needs KERAS_BACKEND=tensorflow
>>> print(compare_litert(model, tfl, x))

``to_qonnx`` needs ``onnx`` (and ``qonnx`` for cleanup / execution),
``to_litert`` needs TensorFlow and, for running models, ``ai-edge-litert``.
"""

from .verify import (  # noqa: F401
    compare_litert,
    compare_qonnx,
    exactness_report,
    keras_reference,
    run_litert,
    run_qonnx,
)


def to_qonnx(*args, **kwargs):
    """See :func:`qkeras.export.qonnx.to_qonnx`."""
    from .qonnx import to_qonnx as _f

    return _f(*args, **kwargs)


def to_litert(*args, **kwargs):
    """See :func:`qkeras.export.litert.to_litert`."""
    from .litert import to_litert as _f

    return _f(*args, **kwargs)
