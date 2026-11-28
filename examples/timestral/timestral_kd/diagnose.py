"""Where does quantisation hurt?  Float vs quantised student, layer by layer.

    from timestral_kd import diagnose
    diagnose.compare_layers("runs/students/room/B_d16", "runs/data/room.npz")

The float weights of a trained student are put into the quantised graph (exactly what the QAT
phase starts from) and every layer's output is compared on test windows: relative RMS error and
the largest magnitude in float and in the quantised model.  A quantised maximum far above the
float one (typically at a format limit such as 8.0) means a fixed-point range or resolution
problem, e.g. RMSNorm on near-flat tokens (fix: ``norm_eps`` in the student config).
"""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from qkeras.distill.trainer import transfer_weights

from . import student as stu
from . import train


def compare_layers(run, bundle, n_windows: int = 128, weights: str = "float.weights.h5") -> pd.DataFrame:
    """Per-layer float vs quantised comparison (rows in network order)."""
    run = Path(run)
    cfg = stu.StudentConfig.from_dict(json.loads((run / "config.json").read_text())["student"])
    b, _ = train.load_bundle(Path(bundle))
    xs = train.prepare_split(b, "test", cfg)["xs"][:n_windows]
    V = xs.shape[1]
    fm = stu.build_student(cfg, V, "float")
    fm.load_weights(str(run / weights))
    qm = stu.build_student(cfg, V, cfg.preset)
    transfer_weights(fm, qm)
    qnames = {layer.name for layer in qm.layers}
    names = [layer.name for layer in fm.layers
             if layer.name in qnames and not isinstance(layer, keras.layers.InputLayer)]

    def outputs(model):
        sub = keras.Model(model.inputs, [model.get_layer(n).output for n in names])
        return [np.asarray(o) for o in sub.predict(xs, verbose=0)]

    rows = []
    for n, f, q in zip(names, outputs(fm), outputs(qm)):
        if f.shape != q.shape:
            continue
        rel = float(np.sqrt(np.mean((f - q) ** 2)) / (np.sqrt(np.mean(f ** 2)) + 1e-9))
        rows.append({"layer": n, "rel_error": rel, "float_max": float(np.max(np.abs(f))),
                     "quant_max": float(np.max(np.abs(q)))})
    df = pd.DataFrame(rows).set_index("layer")
    df["max_ratio"] = df["quant_max"] / df["float_max"].clip(lower=1e-9)
    return df
