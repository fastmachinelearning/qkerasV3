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
"""Tests for qkeras.zoo (all backends)."""

import keras
import numpy as np
import pytest

from qkeras import zoo


@pytest.mark.parametrize("name", zoo.list_models(verbose=False))
def test_build_and_run(name):
    kw = {"input_shape": (64, 64, 3), "classes": 10} if name == "mobilenet_v2" else {}
    m = zoo.get(name, w_bits=4, a_bits=4, **kw)
    x = np.zeros((2, *m.input_shape[1:]), np.float32)
    y = keras.ops.convert_to_numpy(m(x, training=False))
    assert y.shape[0] == 2 and np.all(np.isfinite(y))


def test_unknown_model():
    with pytest.raises(KeyError):
        zoo.get("nope")


def test_unknown_option():
    with pytest.raises(TypeError):
        zoo.get("digits_cnn", nonsense=3)
