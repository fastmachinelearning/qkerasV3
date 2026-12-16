"""str(quantizer) must be parseable back into an equivalent quantizer.

qkeras stores quantizers in configs and in qtools/print_qstats output as
strings, so `get_quantizer(str(q))` has to reproduce the same quantizer.
"""

import keras
import numpy as np
import pytest
from numpy.testing import assert_allclose

from qkeras.quantizers import get_quantizer


def _np(x):
    """Tensor/variable -> numpy on every backend (np.array() fails on torch
    tensors that require grad)."""
    return keras.ops.convert_to_numpy(x)


DETERMINISTIC = [
    "quantized_bits(4,0,1)",
    "quantized_bits(8,3,1,alpha='auto_po2')",
    "quantized_bits(6,2,0,keep_negative=False)",
    "quantized_relu(4)",
    "quantized_relu(6,2)",
    "quantized_relu(4,0,use_sigmoid=1)",
    "quantized_ulaw(8,0,255)",
    "quantized_tanh(4)",
    "quantized_sigmoid(4)",
    "quantized_po2(4)",
    "quantized_po2(5,2)",
    "quantized_relu_po2(4)",
    "quantized_relu_po2(6,8)",
    "quantized_hswish(4,0)",
    "quantized_hswish(6,2,relu_shift=4,relu_upper_bound=8)",
    "quantized_linear(4,1,alpha='auto_po2')",
    "binary()",
    "binary(alpha='auto_po2',use_01=True)",
    "ternary()",
    "ternary(alpha='auto')",
]

STOCHASTIC = [
    "stochastic_binary()",
    "stochastic_binary(alpha='auto')",
    "stochastic_ternary()",
    "stochastic_ternary(alpha='auto',threshold=0.3,temperature=4)",
    "bernoulli()",
    "bernoulli(alpha=2.0)",
]


@pytest.mark.parametrize("spec", DETERMINISTIC)
def test_str_round_trip_gives_same_values(spec):
    q = get_quantizer(spec)
    text = str(q)
    q2 = get_quantizer(text)
    assert str(q2) == text

    x = np.linspace(-4.0, 4.0, 81).astype("float32").reshape(9, 9)
    assert_allclose(_np(q2(x)), _np(q(x)), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("spec", STOCHASTIC)
def test_str_round_trip_stochastic(spec):
    q = get_quantizer(spec)
    text = str(q)
    q2 = get_quantizer(text)
    assert type(q2) is type(q)
    assert str(q2) == text


def test_quantized_hswish_str():
    """Regression: __str__ asserted that a string was an int and always failed."""
    assert str(get_quantizer("quantized_hswish(4,0)")).startswith(
        "quantized_hswish(4,0"
    )
