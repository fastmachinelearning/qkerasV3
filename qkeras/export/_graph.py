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
"""Walk a Keras 3 functional / sequential model into a flat, topologically
ordered list of nodes that both exporters consume."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import keras


class UnsupportedLayerError(NotImplementedError):
    pass


@dataclass
class GNode:
    layer: Any
    inputs: list[str]
    outputs: list[str]
    in_shapes: list[tuple]
    out_shapes: list[tuple]

    @property
    def cls(self) -> str:
        return type(self.layer).__name__


@dataclass
class Graph:
    nodes: list[GNode]
    inputs: list[str]
    outputs: list[str]
    shapes: dict[str, tuple] = field(default_factory=dict)

    def consumers(self, key: str) -> list[GNode]:
        return [n for n in self.nodes if key in n.inputs]

    def producer(self, key: str) -> GNode | None:
        for n in self.nodes:
            if key in n.outputs:
                return n
        return None


def _functional(model):
    if isinstance(model, keras.Sequential):
        f = getattr(model, "_functional", None)
        if f is None:
            raise ValueError(
                "Sequential model has no defined input shape; build it with "
                "keras.Input(...) first."
            )
        return f
    if not hasattr(model, "_nodes_by_depth"):
        raise UnsupportedLayerError(
            "Only Functional and Sequential models are supported "
            "(subclassed models have no static graph)."
        )
    return model


def _shape(t) -> tuple:
    return tuple(t.shape)


def walk(model) -> Graph:
    f = _functional(model)
    names: dict[int, str] = {}
    used: set[str] = set()

    def name_for(t, hint):
        if id(t) in names:
            return names[id(t)]
        n = hint
        i = 1
        while n in used:
            n = f"{hint}_{i}"
            i += 1
        used.add(n)
        names[id(t)] = n
        return n

    nodes: list[GNode] = []
    shapes: dict[str, tuple] = {}

    def add_model(fm, bind: dict[int, str] | None):
        # bind maps id(inner input tensor) -> outer key (for nested models)
        if bind:
            for tid, key in bind.items():
                names[tid] = key
        for depth in sorted(fm._nodes_by_depth, reverse=True):
            for node in fm._nodes_by_depth[depth]:
                op = node.operation
                if isinstance(op, keras.layers.InputLayer):
                    for t in node.outputs:
                        if id(t) not in names:
                            k = name_for(t, op.name)
                            shapes[k] = _shape(t)
                    continue
                in_keys = [names[id(t)] for t in node.input_tensors]
                if isinstance(op, keras.Model):
                    inner = _functional(op)
                    b = {id(t): k for t, k in zip(inner.inputs, in_keys)}
                    add_model(inner, b)
                    # bind outputs of nested model to node outputs
                    for t_in, t_out in zip(inner.outputs, node.outputs):
                        names[id(t_out)] = names[id(t_in)]
                    continue
                outs = node.outputs
                out_keys = [
                    name_for(t, op.name if len(outs) == 1 else f"{op.name}:{i}")
                    for i, t in enumerate(outs)
                ]
                for k, t in zip(out_keys, outs):
                    shapes[k] = _shape(t)
                nodes.append(
                    GNode(
                        layer=op,
                        inputs=in_keys,
                        outputs=out_keys,
                        in_shapes=[_shape(t) for t in node.input_tensors],
                        out_shapes=[_shape(t) for t in outs],
                    )
                )

    add_model(f, None)
    ins = [names[id(t)] for t in f.inputs]
    outs = [names[id(t)] for t in f.outputs]
    return Graph(nodes=nodes, inputs=ins, outputs=outs, shapes=shapes)


def mro_names(layer) -> list[str]:
    return [c.__name__ for c in type(layer).__mro__]
