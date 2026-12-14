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
"""Model zoo of quantized mobile / edge networks.

>>> from qkeras import zoo
>>> zoo.list_models()
>>> m = zoo.get("kws_ds_cnn", w_bits=4, a_bits=4)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import models as _m
from .models import QCfg  # noqa: F401


@dataclass(frozen=True)
class Entry:
    name: str
    build: Callable
    task: str
    dataset: str
    input_shape: tuple
    note: str


REGISTRY: dict[str, Entry] = {
    e.name: e
    for e in [
        Entry(
            "vww_mobilenet_v1",
            _m.vww_mobilenet_v1,
            "person detection (visual wake words)",
            "COCO-VWW",
            (96, 96, 3),
            "MLPerf Tiny VWW",
        ),
        Entry(
            "kws_ds_cnn",
            _m.kws_ds_cnn,
            "keyword spotting",
            "Speech Commands v2 (MFCC 49x10)",
            (49, 10, 1),
            "MLPerf Tiny KWS",
        ),
        Entry(
            "ic_resnet8",
            _m.ic_resnet8,
            "image classification",
            "CIFAR-10",
            (32, 32, 3),
            "MLPerf Tiny IC",
        ),
        Entry(
            "ad_autoencoder",
            _m.ad_autoencoder,
            "acoustic anomaly detection",
            "ToyADMOS / MIMII (5x128 log-mel)",
            (640,),
            "MLPerf Tiny AD",
        ),
        Entry(
            "mobilenet_v2",
            _m.mobilenet_v2,
            "image classification / backbone",
            "ImageNet (128x128, a=0.35)",
            (128, 128, 3),
            "inverted residuals",
        ),
        Entry(
            "har_cnn1d",
            _m.har_cnn1d,
            "human activity recognition",
            "UCI-HAR (IMU 128x9)",
            (128, 9),
            "Conv1D",
        ),
        Entry(
            "digits_cnn",
            _m.digits_cnn,
            "digit recognition",
            "MNIST",
            (28, 28, 1),
            "hello-world",
        ),
    ]
}


def list_models(verbose: bool = True) -> list[str]:
    if verbose:
        print(f"{'name':18s} {'task':38s} {'input':15s} {'dataset':34s} note")
        for e in REGISTRY.values():
            print(
                f"{e.name:18s} {e.task:38s} {str(e.input_shape):15s} "
                f"{e.dataset:34s} {e.note}"
            )
    return list(REGISTRY)


def get(name: str, **kwargs):
    """Build a zoo model. kwargs: builder args (classes, input_shape, alpha, ...)
    and/or QCfg fields (w_bits, a_bits, a_int, in_bits, in_int, b_bits, b_int,
    w_alpha)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}'. Available: {', '.join(REGISTRY)}")
    return REGISTRY[name].build(**kwargs)
