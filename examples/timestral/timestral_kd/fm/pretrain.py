"""Pre-train a GateMate-sized forecaster from scratch (no teacher): pinball loss on the ground truth.

The model is the student architecture (default ``configs/students/B_d16_L1_b3_ci_p70.json`` with
``norm_eps = 1/16`` and no pruning), trained on univariate windows (context + horizon) streamed from
a weighted mixture of sources -- the synthetic generator (:mod:`.synth`) and datasets of the real
corpus (:mod:`.corpus`).  Windows are normalised exactly as for the distilled students (causal
per-patch scaling + asinh), so a pre-trained model is used like any student: ``zeroshot.
student_forecaster``, ``train.run(..., init=<run>)`` for fine-tuning, ``deploy`` for the GateMate.

Stages (each writes ``<out>/config.json``, ``float.weights.h5`` / ``qat.weights.h5``, ``history.json``;
QAT also a minimal ``metrics.json`` so that ``deploy`` accepts the run)::

    python -m timestral_kd fm-pretrain --stage float --sources synth=1 --make-pool 3000000 --epochs 40 \
        --steps 1000 --out runs/fm/synth                                  # A: synthetic
    python -m timestral_kd fm-pretrain --stage float --sources synth=0.2,real=0.8 --init runs/fm/synth \
        --epochs 40 --steps 1000 --lr 1e-3 --out runs/fm/synth_real       # B: real corpus
    python -m timestral_kd fm-pretrain --stage float --range-clip --sources synth=0.2,real=0.8 \
        --init runs/fm/synth_real --epochs 15 --steps 1000 --lr 5e-4 --out runs/fm/fm_w6   # range-matched
    python -m timestral_kd fm-pretrain --stage qat --preset B3W6 --sources synth=0.2,real=0.8 \
        --init runs/fm/fm_w6 --epochs 20 --steps 1000 --lr 1e-4 --out runs/fm/fm_w6      # C: QAT

Plain B3 QAT loses most of the gain over seasonal naive, because 3-bit weights dominate the error of a
model trained on broad data; ``B3W6`` (B3 with 6-bit weights, every other format B3, so the same GateMate
engine) keeps it.  ``--range-clip`` makes the float model saturate where the fixed-point model does (no
cost in float).  Numbers: examples/timestral/README.md, "Foundation model".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import keras
import numpy as np

from qkeras.distill.losses import QuantileDistillLoss, gt_pinball_metric
from qkeras.distill.trainer import transfer_weights

from .. import paths
from .. import student as stu
from .. import teacher as tch

CLIP = 10.0
MIN_STD = 1e-6


def default_config() -> dict:
    conf = json.loads((paths.CONFIGS / "students" / "B_d16_L1_b3_ci_p70.json").read_text())
    s = {**conf["student"], "name": "fm_d16_L1_b3", "norm_eps": 1 / 16}
    return {"student": s}


# ----------------------------------------------------------------------------- window sources
def _pool_chunk(args):
    from . import synth

    n, length, seed, mix = args
    return synth.generate(n, length, seed=seed, mix=mix).astype(np.float32)


def make_synth_pool(path, n: int, length: int, seed: int = 0, mix: dict | None = None, processes: int | None = None,
                    chunk: int = 20_000) -> Path:
    """Generate ``n`` synthetic windows with a process pool (the generator is GIL-bound) -> ``path`` (.npy)."""
    import multiprocessing as mp

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(min(chunk, n - i), length, (seed, i // chunk), mix) for i in range(0, n, chunk)]
    out = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=(n, length))
    with mp.get_context("spawn").Pool(processes or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for k, block in enumerate(pool.imap(_pool_chunk, jobs)):
            out[k * chunk: k * chunk + len(block)] = block
    out.flush()
    del out
    os.replace(path.with_suffix(".tmp.npy"), path)
    return path


class SynthSource:
    """Synthetic windows: rows of a pre-generated pool (``make_synth_pool``) if given, else fresh
    series from :func:`synth.generate` for every batch (GIL-bound, ~5k windows/s)."""

    def __init__(self, length: int, mix: dict | None = None, pool=None):
        self.length, self.mix = length, mix
        self.pool = np.load(pool, mmap_mode="r") if pool is not None else None
        if self.pool is not None and self.pool.shape[1] < length:
            raise ValueError(f"synthetic pool windows are {self.pool.shape[1]} steps, need {length}")

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.pool is not None:
            idx = np.sort(rng.integers(len(self.pool), size=n))
            return np.asarray(self.pool[idx, : self.length], np.float32)[rng.permutation(n)]
        from . import synth

        return synth.generate(n, self.length, seed=int(rng.integers(2**31)), mix=self.mix).astype(np.float32)


def valid_starts(s: np.ndarray, length: int, ctx: int, min_std: float = MIN_STD) -> np.ndarray:
    """Start indices of windows ``s[t:t+length]`` that are NaN-free and whose context is not constant."""
    n = len(s) - length + 1
    if n <= 0:
        return np.zeros(0, np.int64)
    bad = ~np.isfinite(s)
    nan_c = np.concatenate([[0], np.cumsum(bad)])
    ok = (nan_c[length:length + n] - nan_c[:n]) == 0
    v = np.where(bad, 0.0, s).astype(np.float64)
    c1 = np.concatenate([[0.0], np.cumsum(v)])
    c2 = np.concatenate([[0.0], np.cumsum(v * v)])
    m = (c1[ctx:ctx + n] - c1[:n]) / ctx
    var = (c2[ctx:ctx + n] - c2[:n]) / ctx - m * m
    ok &= var > np.maximum(min_std * min_std, 1e-10 * m * m)      # relative guard against cumsum round-off
    return np.flatnonzero(ok)


class SeriesSource:
    """Uniformly random valid windows (NaN-free, non-constant context) from a list of 1-D series.

    Valid starts are computed once per series (:func:`valid_starts`); series are drawn with
    probability proportional to their number of valid windows.
    """

    def __init__(self, series: list[np.ndarray], length: int, ctx: int):
        self.length, self.ctx = length, ctx
        self.series, self.starts = [], []
        for s in series:
            s = np.asarray(s, np.float32)
            st = valid_starts(s, length, ctx)
            if len(st):
                self.series.append(s)
                self.starts.append(st.astype(np.int32 if len(s) < 2**31 else np.int64))
        if not self.series:
            raise ValueError(f"no valid window of {length} steps (NaN-free, non-constant context)")
        w = np.array([len(st) for st in self.starts], float)
        self.n_windows = int(w.sum())
        self.p = w / w.sum()

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        out = np.empty((n, self.length), np.float32)
        idx = rng.choice(len(self.series), n, p=self.p)
        for k, i in enumerate(idx):
            st = self.starts[i]
            t = int(st[rng.integers(len(st))])
            out[k] = self.series[i][t:t + self.length]
        return out


class MixtureSource:
    """Weighted mixture of sources; each batch is split multinomially and shuffled."""

    def __init__(self, sources: dict, weights: dict):
        self.names = [k for k in sources if weights.get(k, 0) > 0]
        self.sources = sources
        w = np.array([weights[k] for k in self.names], float)
        self.p = w / w.sum()

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        counts = rng.multinomial(n, self.p)
        parts = [self.sources[k].sample(rng, c) for k, c in zip(self.names, counts) if c > 0]
        x = np.concatenate(parts)
        return x[rng.permutation(n)]


def to_training(windows: np.ndarray, cfg: stu.StudentConfig):
    """Raw windows ``(n, ctx+hor)`` -> student inputs ``(n, 1, ctx)`` and targets ``(n, 1, hor, 1)``."""
    x = windows[:, None, : cfg.ctx_steps]
    y = windows[:, None, cfg.ctx_steps: cfg.ctx_steps + cfg.hor_steps]
    xs, loc, sc = tch.student_frame(x, cfg.patch_size)
    yn = np.clip(tch.to_student_space(y, loc, sc), -CLIP, CLIP)
    return xs.astype(np.float32), yn[..., None].astype(np.float32)


class WindowStream(keras.utils.PyDataset):
    """``steps`` batches per epoch from a source; batch ``i`` of epoch ``e`` is seeded by (seed, e, i)."""

    def __init__(self, source, cfg: stu.StudentConfig, batch: int, steps: int, seed: int = 0, **kw):
        super().__init__(**kw)
        self.source, self.cfg, self.batch, self.steps, self.seed = source, cfg, batch, steps, seed
        self.epoch = 0

    def __len__(self):
        return self.steps

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        return to_training(self.source.sample(rng, self.batch), self.cfg)

    def on_epoch_end(self):
        self.epoch += 1


# ----------------------------------------------------------------------------- sources from names
def build_sources(spec: dict, cfg: stu.StudentConfig, corpus_root=None, val_frac: float = 0.02, seed: int = 0,
                  synth_pool=None):
    """``{"synth": w, "real": w, "<dataset>": w, ...}`` -> (train source, validation windows, weights).

    ``real`` = every pre-training dataset of the corpus, weighted by sqrt(number of windows) so the
    largest datasets do not dominate.  ``val_frac`` of the series of every real dataset (whole series)
    are kept for validation; validation windows of the synthetic source come from a fixed seed.
    """
    length = cfg.ctx_steps + cfg.hor_steps
    rng = np.random.default_rng(seed)
    train, val = {}, []
    names = [k for k in spec if k != "synth"]
    real_names = []
    if names:
        from . import corpus

        real_names = [k for k, d in corpus.DATASETS.items() if d["split"] == "train"] if "real" in spec else []
        names = real_names + [k for k in spec if k not in ("synth", "real")]
    real_w = {}
    for name in names:
        try:
            series = [s for s in corpus.load_built(name, corpus_root) if len(s) >= length]
        except FileNotFoundError:
            continue
        if not series:
            continue
        perm = rng.permutation(len(series))
        n_val = max(1, int(round(val_frac * len(series)))) if len(series) > 10 else 0
        try:
            train[name] = SeriesSource([series[i] for i in perm[n_val:]], length, cfg.ctx_steps)
        except ValueError as e:
            print(f"[sources] {name}: skipped ({e})", flush=True)
            continue
        real_w[name] = math.sqrt(train[name].n_windows)
        try:
            val.append(SeriesSource([series[i] for i in perm[:n_val]], length, cfg.ctx_steps).sample(rng, 256))
        except (ValueError, IndexError):
            pass
    weights = {}
    if "synth" in spec:
        train["synth"] = SynthSource(length, pool=synth_pool)
        weights["synth"] = spec["synth"]
        val.append(SynthSource(length).sample(np.random.default_rng(12345), 1024))
    tot = sum(real_w[k] for k in real_names if k in real_w)
    for k in real_names:
        if k in real_w:
            weights[k] = spec["real"] * real_w[k] / tot
    for k in spec:
        if k not in ("synth", "real") and k in train:
            weights[k] = spec[k]
    vx = np.concatenate(val) if val else None
    return MixtureSource(train, weights), vx, weights


# ----------------------------------------------------------------------------- training
# Hardware formats pinned for foundation-model deploys.  With the default 12-bit input (steps of 1/256 on
# the asinh scale) the engine drifts from the Keras QAT model on smooth series (Chronos Benchmark II
# exchange rate: MASE 2.57 vs 2.12); 16 bits (1/4096) reproduces the QAT model.  No extra logic: the
# engine datapath is already wider, only scale constants change; >16 bits would overflow the firmware.
FM_HW = {"in_bits": 16}


def write_deploy_metrics(out, cfg: stu.StudentConfig) -> None:
    """Minimal ``metrics.json`` so that ``deploy`` / ``hw`` accept a foundation-model run (channel-independent: V=1)."""
    out = Path(out)
    old = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
    (out / "metrics.json").write_text(json.dumps({**old, "name": cfg.name, "dataset": "foundation", "V": 1,
                                                  "preset": cfg.preset, "deployment": cfg.deployment,
                                                  "variate_every": cfg.variate_every,
                                                  "hw": {**FM_HW, **old.get("hw", {})}}, indent=1))


def pretrain(out, sources: dict, stage: str = "float", init=None, conf: dict | None = None, epochs: int = 20,
             steps: int = 500, batch: int = 256, lr: float | None = None, corpus_root=None, seed: int = 0,
             workers: int = 1, verbose: int = 2, synth_pool=None, range_clip: bool | None = None,
             preset: str | None = None) -> dict:
    """One pre-training stage; returns the history dict.

    ``stage="float"``: float model (optionally initialised from ``init``'s float weights).
    ``stage="qat"``: the quantised model of the config preset, initialised from ``init``'s float
    weights (or ``out``'s), trained with a smaller learning rate.
    ``range_clip``: override ``StudentConfig.range_clip`` (float model clipped to the fixed-point
    range of the preset, so that QAT starts from a model that already fits the B3 ranges).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    init = Path(init) if init is not None else None
    if conf is None:                 # config of the run the weights come from (init, else out for in-place QAT)
        src_dir = init if init is not None else (out if stage == "qat" else None)
        conf = (json.loads((src_dir / "config.json").read_text())
                if src_dir is not None and (src_dir / "config.json").exists() else default_config())
    if range_clip is not None:
        conf = {**conf, "student": {**conf["student"], "range_clip": bool(range_clip)}}
    if preset is not None:                       # QAT preset override, e.g. B3W4
        conf = {**conf, "student": {**conf["student"], "preset": preset}}
    cfg = stu.StudentConfig.from_dict(conf["student"])
    keras.utils.set_random_seed(seed)
    src, vx, weights = build_sources(sources, cfg, corpus_root, seed=seed, synth_pool=synth_pool)
    val = to_training(vx, cfg) if vx is not None else None

    if stage == "float":
        model = stu.build_student(cfg, 1, "float")
        if init is not None:
            model.load_weights(str(init / "float.weights.h5"))
        lr = lr or 2e-3
    elif stage == "qat":
        fsrc = init or out
        fm = stu.build_student(cfg, 1, "float")
        fm.load_weights(str(fsrc / "float.weights.h5"))
        model = stu.build_student(cfg, 1, cfg.preset)
        transfer_weights(fm, model)
        lr = lr or 3e-4
    else:
        raise ValueError("stage must be 'float' or 'qat'")

    sched = keras.optimizers.schedules.CosineDecay(lr, epochs * steps, alpha=0.05)
    model.compile(optimizer=keras.optimizers.Adam(sched, clipnorm=1.0), loss=QuantileDistillLoss(cfg.knots, 1.0),
                  metrics=[gt_pinball_metric(cfg.knots)])
    wname = "float.weights.h5" if stage == "float" else "qat.weights.h5"
    cbs = [keras.callbacks.ModelCheckpoint(str(out / wname), monitor="val_gt_pinball" if val else "gt_pinball",
                                           save_best_only=True, save_weights_only=True, mode="min")]
    stream = WindowStream(src, cfg, batch, steps, seed=seed, workers=workers, use_multiprocessing=False)
    t0 = time.time()
    h = model.fit(stream, epochs=epochs, validation_data=val, callbacks=cbs, verbose=verbose)
    hist = {k: [float(v) for v in vs] for k, vs in h.history.items()}
    old = json.loads((out / "config.json").read_text()).get("pretrain", {}) if (out / "config.json").exists() else {}
    meta = {"student": cfg.to_dict(), "pretrain": {**old, stage: {
        "sources": sources, "weights": weights, "init": str(init) if init else None, "epochs": epochs,
        "steps": steps, "batch": batch, "lr": lr, "seed": seed, "seconds": round(time.time() - t0, 1),
        "synth_pool": str(synth_pool) if synth_pool else None,
        "windows_seen": epochs * steps * batch}}}
    if stage == "qat" and init is not None and init.resolve() != out.resolve():
        (out / "float.weights.h5").write_bytes((init / "float.weights.h5").read_bytes())
    (out / "config.json").write_text(json.dumps(meta, indent=1))
    if stage == "qat":
        write_deploy_metrics(out, cfg)
    hpath = out / "history.json"
    allh = json.loads(hpath.read_text()) if hpath.exists() else {}
    allh[stage] = hist
    hpath.write_text(json.dumps(allh))
    return hist


def parse_sources(text: str) -> dict:
    """``"synth=0.2,real=0.8"`` -> ``{"synth": 0.2, "real": 0.8}``."""
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v) if v else 1.0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("float", "qat"), default="float")
    ap.add_argument("--sources", default="synth=1", help="e.g. synth=0.2,real=0.8 or synth=1,monash_traffic=1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=None, help="run directory to start from")
    ap.add_argument("--corpus", type=Path, default=None, help="built corpus (default runs/fm/corpus)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=500, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--synth-pool", type=Path, default=None, help="pre-generated synthetic windows (.npy)")
    ap.add_argument("--make-pool", type=int, default=0, help="generate a pool of this many windows first")
    ap.add_argument("--range-clip", action="store_true", default=None,
                    help="clip the float model to the preset's fixed-point ranges (range-matched training)")
    ap.add_argument("--preset", default=None, help="override the QAT preset of the config (e.g. B3W4)")
    a = ap.parse_args(argv)
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    corpus_root = a.corpus or paths.RUNS / "fm" / "corpus"
    if a.make_pool:
        a.synth_pool = a.synth_pool or paths.RUNS / "fm" / "synth_pool.npy"
        make_synth_pool(a.synth_pool, a.make_pool, 320, seed=a.seed + 1000)
    pretrain(a.out, parse_sources(a.sources), a.stage, a.init, epochs=a.epochs, steps=a.steps, batch=a.batch,
             lr=a.lr, corpus_root=corpus_root, seed=a.seed, workers=a.workers, synth_pool=a.synth_pool,
             range_clip=a.range_clip, preset=a.preset)


if __name__ == "__main__":
    main()
