"""Synthetic univariate series for pre-training a tiny forecasting foundation model.

Every family is a generator ``f(rng, n, length) -> float32 (n, length)``; :func:`generate`
draws a mixture of them (deterministic for a seed) and :class:`SynthStream` yields endless
seeded training batches.  All series are univariate (the student is channel independent).

Families
    kernel_synth          Gaussian processes with a random composition (``+`` / ``*``) of 1-5 kernels
                          from a bank (periodic ExpSineSquared at sampling-rate periods, RBF, linear
                          DotProduct, RationalQuadratic, White), as in Chronos KernelSynth.
    trend_season          trend (none / linear / exponential / damped / piecewise) combined additively
                          or multiplicatively with 0-3 Fourier seasonalities and noise (ForecastPFN style).
    arma                  stationary AR(p)/ARMA(p, q), ARIMA(1) and random walk with drift, with
                          heteroscedastic (slowly varying volatility, Student-t) innovations.
    regime                level shifts, Markov switching between 2-3 seasonal patterns, structural
                          breaks in slope and variance.
    spikes_intermittent   sparse (decaying) spikes on a baseline, zero-inflated Poisson / negative
                          binomial intermittent counts, on/off (machine) signals.
    process               :func:`timestral_kd.data.synthetic_process` (delayed first-order plant
                          dynamics), each variate becomes one univariate row.

GP sampling (kernel_synth)
    Exact GP sampling needs a Cholesky factor per series (O(L^3); ~10 ms at L = 1024), so the
    series are drawn with random Fourier features instead: the composition is expanded into a
    sum of products; every product of stationary kernels is sampled as
    ``sum_f sqrt(1 / F) (a_f cos(w_f t) + b_f sin(w_f t))`` with ``F = 128`` frequencies drawn from
    the product's spectral density (the convolution of the factors' densities, i.e. the sum of one
    frequency per factor).  Spectral densities: RBF -> Gaussian; RationalQuadratic -> Gaussian with
    Gamma-distributed precision; ExpSineSquared -> discrete harmonics ``2 pi k / p`` with weights
    ``exp(-z) I_k(z)``, ``z = 1 / l^2``.  Linear factors are exact (features ``sigma0`` and
    ``t / L``: ``k_lin * k_s`` is sampled as ``sigma0 g_1(t) + (t/L) g_2(t)`` with independent
    ``g``), White factors give independent noise with the product's variance on the diagonal.
    The covariance equals the kernel in expectation over the frequencies; the cost is O(F L)
    per series and independent of the GP length scale, so long series (1024+) stay cheap.

Magnitudes
    Each series (except counts, on/off and ``process``, which have their own scales) is
    standardised and mapped to ``level + scale * z`` with a log-uniform scale (1e-2 .. 1e3) and a
    level that can be zero, negative or large; about a third of the series is made strictly
    positive (``exp`` or ``softplus`` transform) to mimic concentrations, prices and loads.
"""

from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
from scipy import signal, special

# ----------------------------------------------------------------------------- shared helpers

# Seasonal periods (in steps) typical for 10-min, 15-min, 30-min, hourly, daily, weekly, monthly data.
PERIODS = (4, 6, 7, 12, 14, 24, 30, 48, 52, 96, 144, 168, 336, 365, 672, 1008)
_F = 128                  # random Fourier features per product term


def _periods_for(rng: np.random.Generator, length: int, k: int = 1) -> np.ndarray:
    """``k`` periods: 75 % from :data:`PERIODS` (those up to ``length / 1.5``), else log-uniform."""
    bank = np.array([p for p in PERIODS if p <= length / 1.5], dtype=np.float64)
    out = np.empty(k)
    for i in range(k):
        if rng.random() < 0.75 and len(bank):
            out[i] = rng.choice(bank)
        else:
            out[i] = np.exp(rng.uniform(np.log(2.5), np.log(max(3.0, length / 2))))
    return out


def _standardise(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-12 else 1.0)


def _magnitude(rng: np.random.Generator, x: np.ndarray, positive_share: float = 0.33) -> np.ndarray:
    """Standardised ``x`` -> realistic level / scale; ``positive_share`` of series strictly positive."""
    z = _standardise(np.asarray(x, np.float64))
    scale = float(np.exp(rng.uniform(np.log(1e-2), np.log(1e3))))
    if rng.random() < positive_share:                          # strictly positive
        if rng.random() < 0.5:
            y = np.exp(rng.uniform(0.1, 0.8) * z)               # log-normal-like, right skewed
        else:
            y = np.logaddexp(0.0, z + rng.uniform(-1.0, 3.0))   # softplus, may approach 0
        return (scale * (y + 1e-6)).astype(np.float32)
    r = rng.random()
    if r < 0.3:
        level = 0.0
    elif r < 0.7:
        level = rng.normal(0.0, 5.0) * scale                    # near zero, either sign
    else:
        level = float(rng.choice([-1, 1])) * np.exp(rng.uniform(0, np.log(200))) * scale
    return (level + scale * z).astype(np.float32)


def _rows(rng, n, length, one: Callable) -> np.ndarray:
    out = np.empty((n, length), np.float32)
    for i in range(n):
        out[i] = one(rng, length)
    return out


# ----------------------------------------------------------------------------- 1. kernel_synth
# A kernel is a tuple (kind, params).  Kinds: per (periodic), rbf, rq, lin, white.

def _random_kernel(rng: np.random.Generator, length: int):
    k = rng.choice(["per", "per", "per", "rbf", "rq", "lin", "white"])   # periodic-heavy bank like Chronos
    if k == "per":
        return ("per", dict(p=float(_periods_for(rng, length)[0]), l=float(rng.choice([0.5, 1.0, 2.0]))))
    if k == "rbf":
        return ("rbf", dict(l=float(np.exp(rng.uniform(np.log(0.01), np.log(1.0)))) * length))
    if k == "rq":
        return ("rq", dict(l=float(np.exp(rng.uniform(np.log(0.01), np.log(1.0)))) * length,
                           a=float(rng.choice([0.1, 1.0, 10.0]))))
    if k == "lin":
        return ("lin", dict(s0=float(rng.choice([0.0, 0.1, 1.0, 10.0]))))
    return ("white", dict(v=float(rng.choice([0.01, 0.1, 1.0]))))


def _composition(rng: np.random.Generator, length: int):
    """Random chain ``k1 op k2 op ... kj`` (j = 1..5, left to right) expanded into a sum of products."""
    j = int(rng.integers(1, 6))
    terms = [[_random_kernel(rng, length)]]
    for _ in range(j - 1):
        k = _random_kernel(rng, length)
        if rng.random() < 0.5:
            terms.append([k])
        else:
            terms = [t + [k] for t in terms]
    if all(all(kind == "white" for kind, _ in t) for t in terms):     # pure noise -> add a smooth part
        terms.append([("rbf", dict(l=0.1 * length))])
    return terms


def _spectral_draw(rng: np.random.Generator, kern, size: int) -> np.ndarray:
    kind, p = kern
    if kind == "rbf":
        return rng.normal(0.0, 1.0 / p["l"], size)
    if kind == "rq":
        tau = rng.gamma(p["a"], 1.0 / (p["a"] * p["l"] ** 2), size)
        return rng.normal(0.0, 1.0, size) * np.sqrt(tau)
    if kind == "per":
        z = 1.0 / p["l"] ** 2
        kmax = int(np.ceil(z + 6 * np.sqrt(z) + 6))
        ks = np.arange(-kmax, kmax + 1)
        w = special.ive(np.abs(ks), z)                      # exp(-z) I_|k|(z), sums to 1
        return 2 * np.pi * rng.choice(ks, size, p=w / w.sum()) / p["p"]
    raise ValueError(kind)


def _sample_term(rng: np.random.Generator, term, t: np.ndarray, length: int) -> np.ndarray:
    stat = [k for k in term if k[0] in ("rbf", "rq", "per")]
    lin = [k for k in term if k[0] == "lin"][:2]              # polynomial degree <= 2
    white = [k for k in term if k[0] == "white"]
    u = t / length
    feats = [np.ones_like(u)]                                 # features of the product of (s0^2 + u u') factors
    for _, p in lin:
        feats = [f * p["s0"] for f in feats] + [f * u for f in feats]
    if white:
        var = np.prod([p["v"] for _, p in white]) * sum(f ** 2 for f in feats)
        return np.sqrt(var) * rng.normal(size=len(t))
    out = np.zeros(len(t))
    for f in feats:
        if not stat:
            g = rng.normal()                                   # only linear factors -> random coefficient
        else:
            w = sum(_spectral_draw(rng, k, _F) for k in stat)
            ph = np.outer(w, t).astype(np.float32)
            a, b = rng.normal(size=(2, _F)).astype(np.float32)
            g = (a @ np.cos(ph) + b @ np.sin(ph)) / np.sqrt(_F)
        out += f * g
    return out


def kernel_synth(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)

    def one(rng, length):
        terms = _composition(rng, length)
        x = sum(np.exp(rng.uniform(np.log(0.3), np.log(3.0))) * _sample_term(rng, tm, t, length) for tm in terms)
        return _magnitude(rng, x)

    return _rows(rng, n, length, one)


# ----------------------------------------------------------------------------- 2. trend_season

def _trend(rng: np.random.Generator, u: np.ndarray) -> np.ndarray:
    kind = rng.choice(["none", "linear", "exp", "damped", "piecewise"], p=[0.15, 0.3, 0.15, 0.2, 0.2])
    if kind == "none":
        return np.zeros_like(u)
    if kind == "linear":
        return rng.normal(0, 1.5) * u
    if kind == "exp":                                         # total growth / decay factor 0.2 .. 5
        return np.expm1(rng.uniform(-1.6, 1.6) * u)
    if kind == "damped":
        return rng.normal(0, 1.5) * (1 - np.exp(-u / rng.uniform(0.05, 0.5)))
    knots = np.sort(rng.uniform(0, 1, rng.integers(1, 4)))
    y = rng.normal(0, 1) * u
    for c in knots:
        y += rng.normal(0, 2) * np.maximum(u - c, 0)
    return y


def _season(rng: np.random.Generator, t: np.ndarray, period: float) -> np.ndarray:
    """Fourier seasonality with 1..4 decaying harmonics, peak amplitude 1."""
    h = int(rng.integers(1, 5))
    k = np.arange(1, h + 1)[:, None]
    amp = rng.normal(0, 1, (h, 2)) / k ** rng.uniform(0.5, 2.0)
    ph = 2 * np.pi * k * t[None, :] / period
    s = (amp[:, :1] * np.cos(ph) + amp[:, 1:] * np.sin(ph)).sum(0)
    return s / (np.abs(s).max() + 1e-9)


def trend_season(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    u = t / length

    def one(rng, length):
        tr = _trend(rng, u)
        n_s = int(rng.choice([0, 1, 2, 3], p=[0.05, 0.45, 0.35, 0.15]))
        per = _periods_for(rng, length, max(n_s, 1))
        seas = np.zeros(length)
        for i in range(n_s):
            seas += rng.uniform(0.1, 1.0) / (i + 1) * _season(rng, t, per[i])
        if rng.random() < 0.5:                                # multiplicative: (level + trend) x (1 + season) x noise
            x = (rng.uniform(1, 3) + tr) * (1 + 0.5 * seas)
            x = x * np.exp(rng.normal(0, rng.uniform(0.005, 0.15), length))
        else:                                                 # additive
            x = tr + seas
            x = x + rng.normal(0, rng.uniform(0.01, 0.4) * (np.std(x) + 0.1), length)
        return _magnitude(rng, x)

    return _rows(rng, n, length, one)


# ----------------------------------------------------------------------------- 3. arma

def _stable_ar(rng: np.random.Generator, p: int) -> np.ndarray:
    """AR polynomial ``[1, a_1, ..., a_p]`` from partial autocorrelations in (-1, 1) (Levinson; always stable)."""
    a = np.array([1.0])
    for k in range(p):
        r = rng.uniform(-0.95, 0.97) if k == 0 else rng.uniform(-0.7, 0.7)
        ext = np.concatenate([a, [0.0]])
        a = ext - r * ext[::-1]
    return a


def _volatility(rng: np.random.Generator, length: int) -> np.ndarray:
    """Slowly varying positive noise scale (exp of a smoothed random walk), median 1; 40 % constant."""
    if rng.random() < 0.4:
        return np.ones(length)
    w = np.cumsum(rng.normal(0, 1, length))
    k = max(3, int(length * rng.uniform(0.02, 0.1)))
    w = np.convolve(w, np.ones(k) / k, mode="same")
    v = np.exp(rng.uniform(0.3, 1.0) * _standardise(w))
    return v / np.median(v)


def arma(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    burn = 100

    def one(rng, length):
        e = rng.standard_t(rng.choice([3, 5, 30]), length + burn)
        e[burn:] *= _volatility(rng, length)
        kind = rng.choice(["ar", "arma", "arima", "rw"], p=[0.3, 0.3, 0.15, 0.25])
        if kind == "rw":
            drift = rng.normal(0, 0.1) if rng.random() < 0.7 else 0.0
            x = np.cumsum(e[burn:] + drift)
        else:
            a = _stable_ar(rng, int(rng.integers(1, 4)))
            b = np.array([1.0])
            if kind != "ar":
                b = np.concatenate([[1.0], rng.uniform(-0.8, 0.8, int(rng.integers(1, 3)))])
            x = signal.lfilter(b, a, e)[burn:]
            if kind == "arima":
                x = np.cumsum(x + rng.normal(0, 0.05))
        return _magnitude(rng, x)

    return _rows(rng, n, length, one)


# ----------------------------------------------------------------------------- 4. regime

def _markov_states(rng: np.random.Generator, length: int, k: int, dwell: float) -> np.ndarray:
    """State path of a sticky Markov chain with ``k`` states and mean dwell time ``dwell`` steps."""
    jumps = rng.random(length) < 1.0 / max(dwell, 1.0)
    jumps[0] = False
    seg = np.cumsum(jumps)
    lab = np.empty(seg[-1] + 1, np.int64)
    lab[0] = rng.integers(0, k)
    for i in range(1, len(lab)):                              # a switch always changes the state
        lab[i] = (lab[i - 1] + rng.integers(1, k)) % k
    return lab[seg]


def regime(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    u = t / length
    ti = np.arange(length)

    def one(rng, length):
        kind = rng.choice(["shifts", "switch", "breaks"])
        ar = signal.lfilter([1.0], [1.0, -rng.uniform(0, 0.9)], rng.normal(0, 1, length))
        if kind == "shifts":                                  # level shifts on a (maybe seasonal) base
            x = np.zeros(length)
            for c in rng.integers(int(0.05 * length), length, int(rng.integers(1, 6))):
                x[c:] += rng.normal(0, 4)
            if rng.random() < 0.5:
                x += rng.uniform(0.5, 2) * _season(rng, t, _periods_for(rng, length)[0])
            x += rng.uniform(0.1, 1.0) * ar
        elif kind == "switch":                                # Markov switching between seasonal patterns
            k = int(rng.integers(2, 4))
            st = _markov_states(rng, length, k, dwell=rng.uniform(0.05, 0.3) * length)
            per = _periods_for(rng, length, k)
            pats = np.stack([rng.normal(0, 2) + rng.uniform(0.3, 2.5) * _season(rng, t, p) for p in per])
            x = pats[st, ti] + rng.uniform(0.05, 0.5) * ar
        else:                                                 # structural breaks in slope and variance
            n_b = int(rng.integers(1, 4))
            seg = np.searchsorted(np.sort(rng.uniform(0.1, 0.9, n_b)), u)
            slope = rng.normal(0, 3, n_b + 1)
            sd = np.exp(rng.normal(0, 0.7, n_b + 1))
            x = np.cumsum(slope[seg]) / length + 0.2 * sd[seg] * ar
            if rng.random() < 0.5:
                x += np.cumsum(rng.normal(0, 0.05 * sd[seg]))
        return _magnitude(rng, x)

    return _rows(rng, n, length, one)


# ----------------------------------------------------------------------------- 5. spikes_intermittent

def spikes_intermittent(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)

    def one(rng, length):
        kind = rng.choice(["spikes", "zip", "negbin", "onoff"])
        if kind == "spikes":                                  # baseline + sparse (decaying) spikes
            base = signal.lfilter([1.0], [1.0, -rng.uniform(0.5, 0.99)], rng.normal(0, 0.1, length))
            if rng.random() < 0.5:
                base += 0.3 * _season(rng, t, _periods_for(rng, length)[0])
            imp = (rng.random(length) < rng.uniform(0.003, 0.03)) * rng.lognormal(1.0, 0.8, length)
            if rng.random() < 0.2:
                imp = -imp                                    # dips instead of spikes
            x = base + signal.lfilter([1.0], [1.0, -rng.uniform(0, 0.8)], imp)
            return _magnitude(rng, x, positive_share=0.5)
        if kind == "onoff":                                   # machine on/off: Markov states with noisy levels
            st = _markov_states(rng, length, 2, dwell=rng.uniform(5, 80))
            on = rng.uniform(1, 10)
            x = st * (on + rng.normal(0, 0.05 * on, length)) + (1 - st) * np.abs(rng.normal(0, 0.02 * on, length))
            return (np.exp(rng.uniform(np.log(1e-1), np.log(1e3))) * x).astype(np.float32)
        rate = np.exp(rng.uniform(np.log(0.2), np.log(20)))  # intermittent demand / event counts
        lam = np.full(length, rate)
        if rng.random() < 0.5:
            lam *= np.exp(rng.uniform(0.2, 1.0) * _season(rng, t, _periods_for(rng, length)[0]))
        if kind == "zip":
            y = rng.poisson(lam) * (rng.random(length) > rng.uniform(0.3, 0.95))
        else:
            r = rng.uniform(0.2, 3.0)
            y = rng.negative_binomial(r, r / (r + lam))
        return y.astype(np.float32)

    return _rows(rng, n, length, one)


# ----------------------------------------------------------------------------- 6. process

def process(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    """Rows of :func:`timestral_kd.data.synthetic_process` (2 drivers + 3 targets per draw), shuffled."""
    from timestral_kd import data as dd

    if n == 0:
        return np.empty((0, length), np.float32)
    arrs = dd.synthetic_process(int(np.ceil(n / 5)), length, seed=int(rng.integers(2**31)))
    rows = np.concatenate(arrs, 0)
    return rows[rng.permutation(len(rows))[:n]].astype(np.float32)


# ----------------------------------------------------------------------------- mixture

FAMILIES: dict[str, Callable[[np.random.Generator, int, int], np.ndarray]] = {
    "kernel_synth": kernel_synth,
    "trend_season": trend_season,
    "arma": arma,
    "regime": regime,
    "spikes_intermittent": spikes_intermittent,
    "process": process,
}

DEFAULT_MIX: dict[str, float] = {
    "kernel_synth": 0.30,
    "trend_season": 0.20,
    "arma": 0.15,
    "regime": 0.15,
    "spikes_intermittent": 0.10,
    "process": 0.10,
}


def generate(n: int, length: int, seed=0, mix: dict[str, float] | None = None, return_labels: bool = False):
    """``n`` univariate series ``float32 (n, length)`` drawn from the family mixture ``mix``.

    ``seed`` is an int, a tuple of ints or a ``np.random.SeedSequence``; the output is a
    deterministic function of ``(n, length, seed, mix)``.  The number of series per family is
    multinomial with the normalised mixture weights (families with weight 0 or missing are not
    used); each family has its own child seed, rows are shuffled.  With ``return_labels`` the
    family name of each row is returned as a second array.
    """
    mix = DEFAULT_MIX if mix is None else mix
    unknown = set(mix) - set(FAMILIES)
    if unknown:
        raise KeyError(f"unknown families {sorted(unknown)}; known: {sorted(FAMILIES)}")
    names = [k for k in FAMILIES if mix.get(k, 0) > 0]
    if not names:
        raise ValueError("mixture has no positive weight")
    w = np.array([mix[k] for k in names], np.float64)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    top, *children = ss.spawn(len(FAMILIES) + 1)
    child = dict(zip(FAMILIES, children))
    rng = np.random.default_rng(top)
    counts = rng.multinomial(n, w / w.sum())
    parts, labels = [np.empty((0, length), np.float32)], []
    for name, c in zip(names, counts):
        if c:
            parts.append(FAMILIES[name](np.random.default_rng(child[name]), int(c), length))
            labels += [name] * int(c)
    perm = rng.permutation(n)
    x = np.ascontiguousarray(np.concatenate(parts, 0)[perm], np.float32)
    if not np.isfinite(x).all():                              # never hand non-finite data to training
        raise FloatingPointError("non-finite synthetic series")
    if return_labels:
        return x, np.asarray(labels, dtype=object)[perm]
    return x


class SynthStream:
    """Endless seeded batches ``float32 (batch, length)``; batch ``i`` is ``generate(batch, length, (seed, i), mix)``.

    Reproducible and restartable (``start`` = index of the first batch).  Use ``next()`` or
    ``itertools.islice`` for a finite number of batches.
    """

    def __init__(self, batch: int, length: int, seed: int = 0, mix: dict[str, float] | None = None, start: int = 0):
        self.batch, self.length, self.seed, self.mix, self.step = int(batch), int(length), int(seed), mix, int(start)

    def __iter__(self) -> Iterator[np.ndarray]:
        return self

    def __next__(self) -> np.ndarray:
        x = generate(self.batch, self.length, seed=(self.seed, self.step), mix=self.mix)
        self.step += 1
        return x


# ----------------------------------------------------------------------------- statistics

def lag1_autocorr(x: np.ndarray) -> np.ndarray:
    """Lag-1 autocorrelation per row (0 for constant rows)."""
    z = np.asarray(x, np.float64)
    z = z - z.mean(1, keepdims=True)
    den = (z ** 2).sum(1)
    num = (z[:, 1:] * z[:, :-1]).sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def dominant_period(x: np.ndarray, min_share: float = 0.2, max_period_frac: float = 0.25):
    """Per row ``(has_dominant_period, period)``.

    A linear trend is removed; the largest periodogram peak (plus its two neighbouring bins)
    must hold ``>= min_share`` of the power at periods ``2 .. max_period_frac * L`` (default: at
    least 4 cycles in the window, so random-walk / trend leakage is not counted as a period).
    """
    x = np.asarray(x, np.float64)
    n, L = x.shape
    t = np.arange(L) - (L - 1) / 2
    A = np.stack([np.ones(L), t], 1)
    coef, *_ = np.linalg.lstsq(A, x.T, rcond=None)
    P = np.abs(np.fft.rfft(x - (A @ coef).T, axis=1)) ** 2
    f = np.fft.rfftfreq(L)
    ok = f >= 1.0 / (max_period_frac * L)
    P, f = P[:, ok], f[ok]
    tot = P.sum(1)
    i = P.argmax(1)
    Pp = np.pad(P, ((0, 0), (1, 1)))
    r = np.arange(n)
    peak = Pp[r, i] + Pp[r, i + 1] + Pp[r, i + 2]
    share = np.where(tot > 0, peak / np.where(tot > 0, tot, 1.0), 0.0)
    return share >= min_share, 1.0 / f[i]
