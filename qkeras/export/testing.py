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
"""Helpers to exercise exporters on untrained models."""

from __future__ import annotations

import numpy as np


def randomize_bn(model, seed: int = 0):
    """Give BatchNorm layers non-trivial statistics (as after training) so
    that equivalence checks are meaningful on randomly initialised models."""
    import keras

    rng = np.random.default_rng(seed)
    for L in model.layers:
        if isinstance(L, keras.layers.BatchNormalization):
            ws = []
            for w in L.weights:
                n = w.name
                shp = tuple(w.shape)
                if "gamma" in n:
                    ws.append(rng.uniform(0.5, 1.5, shp))
                elif "beta" in n:
                    ws.append(rng.normal(0, 0.2, shp))
                elif "mean" in n:
                    ws.append(rng.normal(0, 0.2, shp))
                else:
                    ws.append(rng.uniform(0.05, 0.5, shp))
            L.set_weights([np.asarray(w, np.float32) for w in ws])
    return model


def random_inputs(model, n: int = 64, seed: int = 0, scale: float = 1.0):
    rng = np.random.default_rng(seed)
    xs = [
        rng.normal(0, scale, (n,) + tuple(t.shape[1:])).astype(np.float32)
        for t in model.inputs
    ]
    return xs[0] if len(xs) == 1 else xs
