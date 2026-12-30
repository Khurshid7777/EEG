"""Learned ictal detector: causal epoch features + logistic regression (TZ §7.3, §13).

Increment 9 showed that hand-set global thresholds (rhythmicity, amplitude
factor, channel count, duration) do not transfer between patients. This module
learns how to *combine* the same physiological evidence from many patients:

* **Features** — per 2 s epoch (1 s step), computed *causally* (only the past),
  so the identical code serves offline analysis and the streaming monitor.
  Amplitude is normalised to each channel's own slow baseline (log-RMS minus an
  exponential moving average, τ ≈ 5 min), which removes the between-patient
  amplitude differences that broke the fixed ``amplitude_factor``. Channel
  values are aggregated (max / top-3 mean / mean / fraction of channels), so the
  model is montage-independent; short temporal context captures persistence and
  frequency evolution.
* **Model** — L2-regularised logistic regression (numpy/scipy, no extra
  dependency), class-balanced; stored as plain JSON (feature names, scaling,
  weights) so it is inspectable and versionable — no pickled code.
* **Events** — causal moving average of the probability; an event is a run of
  ≥ ``min_epochs`` epochs with smoothed probability ≥ ``threshold``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from ..contracts.events import Event, EventEvidence, Localization
from .base import Detector

EMA_TAU_EPOCHS = 300.0       # baseline time constant (epochs at 1 s step ≈ 5 min)
INIT_EPOCHS = 30             # baseline initialised from the median of the first 30 epochs
LOG2 = float(np.log(2.0))
LOG15 = float(np.log(1.5))

BASE_FEATURES = [
    "z_max", "z_top3", "z_mean", "z_frac_gt2x",
    "conc_max", "conc_top3", "conc_mean",
    "coinvolved_frac",
    "domf_median", "domf_iqr",
    "rp_delta", "rp_theta", "rp_alpha", "rp_beta", "rp_gamma",
]
CONTEXT_FEATURES = [
    "z_top3_m5", "z_top3_m15", "conc_top3_m5", "conc_top3_m15",
    "coinv_m5", "coinv_m15", "domf_evolution10", "z_top3_trend",
]
FEATURE_NAMES = BASE_FEATURES + CONTEXT_FEATURES


def _top3_mean(a: np.ndarray) -> np.ndarray:
    k = min(3, a.shape[1])
    return np.mean(np.sort(a, axis=1)[:, -k:], axis=1)


def _causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean over the current and previous n-1 samples (shorter at the start)."""
    c = np.cumsum(np.concatenate([[0.0], x]))
    idx = np.arange(1, x.size + 1)
    lo = np.maximum(0, idx - n)
    return (c[idx] - c[lo]) / (idx - lo)


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.empty_like(x)
    out[:k] = x[0]
    out[k:] = x[:-k] if k else x
    return out


LOG_GAP = float(np.log(100.0))  # an epoch 40 dB below the running baseline: a gap / disconnection, not EEG


def causal_baseline(log_rms: np.ndarray, init: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-channel EMA of log-RMS, value *before* each epoch's update. An epoch more than 40 dB
    below the baseline (signal gap filled with zeros, disconnected electrode) does not update it -
    increment 53: a 10-s gap pulled the baseline down ~1.8x and the next minutes looked like
    high-amplitude activity. Relative, so scale-free like the features; identical to the plain EMA
    whenever no such epoch occurs."""
    a = 1.0 / EMA_TAU_EPOCHS
    if init is None:
        init = np.median(log_rms[: min(INIT_EPOCHS, len(log_rms))], axis=0)
    # y[t] = (1-a) y[t-1] + a x[t]; baseline for epoch t is y[t-1]
    y, _ = lfilter([a], [1.0, -(1.0 - a)], log_rms, axis=0, zi=(1.0 - a) * init[None, :])
    base = np.empty_like(log_rms)
    base[0] = init
    base[1:] = y[:-1]
    if not np.any(log_rms < base - LOG_GAP):  # the first gap epoch is found exactly by the plain EMA
        return base
    ema = np.array(init, dtype=float)
    for t in range(log_rms.shape[0]):
        base[t] = ema
        ema = np.where(log_rms[t] < ema - LOG_GAP, ema, (1.0 - a) * ema + a * log_rms[t])
    return base


def ema_next(base_last: np.ndarray, x_last: np.ndarray) -> np.ndarray:
    """The EMA after the last epoch of a chunk (streaming state)."""
    a = 1.0 / EMA_TAU_EPOCHS
    return np.where(x_last < base_last - LOG_GAP, base_last, (1.0 - a) * base_last + a * x_last)


def causal_baseline_gated(log_rms: np.ndarray, init: Optional[np.ndarray] = None,
                          gate: float = LOG15) -> np.ndarray:
    """EMA baseline that does **not** learn from elevated epochs: channel c is
    updated at epoch t only if log_rms[t,c] - baseline[t,c] < ``gate`` (1.5×).
    Prevents a long seizure from being absorbed into "normal" (experimental, v3)."""
    a = 1.0 / EMA_TAU_EPOCHS
    if init is None:
        init = np.median(log_rms[: min(INIT_EPOCHS, len(log_rms))], axis=0)
    ema = np.array(init, dtype=float)
    base = np.empty_like(log_rms)
    for t in range(log_rms.shape[0]):
        base[t] = ema
        upd = (log_rms[t] - ema) < gate
        ema = np.where(upd, (1.0 - a) * ema + a * log_rms[t], ema)
    return base


def base_features(rms: np.ndarray, conc: np.ndarray, domf: np.ndarray,
                  relpow: dict[str, np.ndarray], baseline: np.ndarray) -> np.ndarray:
    z = np.log(np.maximum(rms, 1e-6)) - baseline
    co = ((z > LOG15) & (conc > 0.45)).mean(axis=1)
    q75, q25 = np.percentile(domf, [75, 25], axis=1)
    cols = [
        z.max(axis=1), _top3_mean(z), z.mean(axis=1), (z > LOG2).mean(axis=1),
        conc.max(axis=1), _top3_mean(conc), conc.mean(axis=1),
        co,
        np.median(domf, axis=1), q75 - q25,
    ] + [relpow[b].mean(axis=1) for b in ("delta", "theta", "alpha", "beta", "gamma")]
    return np.column_stack(cols)


def context_features(B: np.ndarray) -> np.ndarray:
    i = {n: k for k, n in enumerate(BASE_FEATURES)}
    zt, ct, co, df = B[:, i["z_top3"]], B[:, i["conc_top3"]], B[:, i["coinvolved_frac"]], B[:, i["domf_median"]]
    ref = _lag(_causal_mean(zt, 20), 10)  # mean of epochs t-29..t-10
    cols = [
        _causal_mean(zt, 5), _causal_mean(zt, 15), _causal_mean(ct, 5), _causal_mean(ct, 15),
        _causal_mean(co, 5), _causal_mean(co, 15), np.abs(df - _lag(df, 10)), zt - ref,
    ]
    return np.column_stack(cols)


# --- feature set v2: + waveform morphology (line length, Teager energy) ---------
MORPH_BASE = ["ll_z_max", "ll_z_top3", "ll_z_mean", "te_z_max", "te_z_top3", "shape_z_top3"]
MORPH_CONTEXT = ["ll_z_top3_m5", "ll_z_top3_m15"]
FEATURE_NAMES_V2 = FEATURE_NAMES + MORPH_BASE + MORPH_CONTEXT


FEATURE_NAMES_V4 = FEATURE_NAMES + ["age_years"]
# increment 27: neonatal rhythmicity (layer3_features.rhythm_ac) + its causal baseline offset
RHYTHM_FEATURES = ["rhy_max", "rhy_top3", "rhy_frac_ge_0.6", "rhy_period_s", "rhy_top3_vs_base"]
FEATURE_NAMES_V5 = FEATURE_NAMES + RHYTHM_FEATURES
RHYTHM_BASE_EPOCHS = 300  # ~5 min


def rhythm_columns(R: np.ndarray, history: Optional[list] = None) -> np.ndarray:
    """[n, 4] raw rhythmicity -> [n, 5]: + top-3 mean minus the median of the last
    RHYTHM_BASE_EPOCHS top-3 values (causal, NaN ignored). ``history`` (a list) carries
    the past values across calls (streaming)."""
    R = np.atleast_2d(np.asarray(R, float))
    hist = history if history is not None else []
    rel = np.full(R.shape[0], np.nan)
    for i, v in enumerate(R[:, 1]):
        if np.isfinite(v):
            hist.append(float(v))
            del hist[:-RHYTHM_BASE_EPOCHS]
            rel[i] = v - float(np.median(hist))
    return np.column_stack([R, rel])


def feature_names(version: int = 1) -> list[str]:
    return {2: FEATURE_NAMES_V2, 4: FEATURE_NAMES_V4, 5: FEATURE_NAMES_V5}.get(version, FEATURE_NAMES)


def names_for_width(n: int) -> list[str]:
    for names in (FEATURE_NAMES, FEATURE_NAMES_V4, FEATURE_NAMES_V2, FEATURE_NAMES_V5, FEATURE_NAMES_V6):
        if len(names) == n:
            return names
    return [f"f{i}" for i in range(n)]


def _morph_logs(rms: np.ndarray, linelen: np.ndarray, teager: np.ndarray) -> list[np.ndarray]:
    ll = np.log(np.maximum(linelen, 1e-6))
    te = np.log(np.maximum(teager, 1e-6))
    shape = ll - np.log(np.maximum(rms, 1e-6))  # sharpness: line length per unit amplitude
    return [ll, te, shape]


def morph_base(logs: list[np.ndarray], bases: list[np.ndarray]) -> np.ndarray:
    zl, zt, zs = (x - b for x, b in zip(logs, bases))
    return np.column_stack([zl.max(axis=1), _top3_mean(zl), zl.mean(axis=1),
                            zt.max(axis=1), _top3_mean(zt), _top3_mean(zs)])


def morph_context(M: np.ndarray) -> np.ndarray:
    zl = M[:, MORPH_BASE.index("ll_z_top3")]
    return np.column_stack([_causal_mean(zl, 5), _causal_mean(zl, 15)])


def _morph_arrays(features):
    extra = getattr(features, "extra", None) or {}
    if "epoch_linelen" not in extra:
        raise ValueError("feature set v2 needs epoch_linelen/epoch_teager (Layer-3 FEATURE_VERSION >= 2)")
    return np.asarray(extra["epoch_linelen"], float), np.asarray(extra["epoch_teager"], float)


def loud_start_ratio(rms) -> float:
    """How much louder the first 30 s are than the first 5 min (median over channels); 1.0 for a recording under 2 min."""
    rms = np.asarray(rms, float)
    if rms.ndim != 2 or len(rms) < 120:
        return 1.0
    return float(np.median(np.median(rms[:INIT_EPOCHS], axis=0) / np.maximum(np.median(rms[:300], axis=0), 1e-9)))


def featurize(features, version: int = 1, age_years: Optional[float] = None, loud_start: Optional[float] = None) -> np.ndarray:
    """Causal per-epoch feature matrix [n_epochs × len(feature_names(version))].

    version 1: frozen increment-10 features; 2: + morphology (rejected, §11);
    3: v1 with the gated baseline (not adopted, §14); 4: v1 + patient age in
    years (NaN when unknown — the trees route missing values)."""
    if version == 3:
        return _featurize_v1(features, gated=True)
    if version == 5:
        X = _featurize_v1(features)
        R = (getattr(features, "extra", None) or {}).get("epoch_rhythm")
        if R is None:
            raise ValueError("feature version 5 needs epoch_rhythm (compute_features(..., rhythm=True))")
        return np.column_stack([X, rhythm_columns(R)]) if X.shape[0] else np.zeros((0, len(FEATURE_NAMES_V5)))
    if version == 4:
        X = _featurize_v1(features)
        age = np.nan if age_years is None else float(age_years)
        return np.column_stack([X, np.full(X.shape[0], age)])
    X = _featurize_v1(features, loud_start=loud_start)
    if version == 1 or X.shape[0] == 0:
        return X if version == 1 else np.zeros((0, len(FEATURE_NAMES_V2)))
    ll, te = _morph_arrays(features)
    logs = _morph_logs(np.asarray(features.epoch_rms, float), ll, te)
    M = morph_base(logs, [causal_baseline(x) for x in logs])
    return np.column_stack([X, M, morph_context(M)])


def _featurize_v1(features, gated: bool = False, loud_start: Optional[float] = None) -> np.ndarray:
    """Causal per-epoch feature matrix [n_epochs × len(FEATURE_NAMES)] for a FeatureSet.

    ``loud_start`` (increment 186, finished recordings only): when the first 30 s are at least this many times louder than
    the first 5 min, the baseline starts from the quieter of the two, not from the first 30 s."""
    rms = np.asarray(features.epoch_rms, dtype=float)
    if rms.size == 0:
        return np.zeros((0, len(FEATURE_NAMES)))
    log_rms = np.log(np.maximum(rms, 1e-6))
    init = None
    if loud_start is not None and loud_start_ratio(rms) >= loud_start:
        init = np.minimum(np.median(log_rms[:INIT_EPOCHS], axis=0), np.median(log_rms[:300], axis=0))
    base = causal_baseline_gated(log_rms) if gated else causal_baseline(log_rms, init=init)
    B = base_features(rms, np.asarray(features.epoch_band_conc, float),
                      np.asarray(features.epoch_domfreq, float),
                      {k: np.asarray(v, float) for k, v in features.epoch_relpow.items()}, base)
    return np.column_stack([B, context_features(B)])


class StreamingFeaturizer:
    """Incremental twin of :func:`featurize` for the real-time monitor.

    Feed epochs as they arrive (``push``); returns the feature rows for epochs
    that became computable. Output concatenated over a stream is identical to
    ``featurize`` on the whole stream (tested): the baseline is initialised from
    the median of the first ``INIT_EPOCHS`` epochs (a 30 s warm-up, emitted at
    once), then updated as the same EMA; context features are computed on a
    bounded tail of base rows long enough to be exact for new rows.

    ``loud_start`` (increment 188, None: off): in the first 5 min, while the first 30 s are this many times louder than
    everything heard so far, the baseline goes down to the median of what was heard. Causal; then the stream is no
    longer identical to ``featurize``.
    """

    _KEEP = 256
    _TRIM_TO = 128

    def __init__(self, loud_start: Optional[float] = None) -> None:
        self.loud_start = loud_start
        self._heard: Optional[np.ndarray] = None      # log-RMS of the first 5 min, only with ``loud_start``
        self._pending: list[tuple] = []
        self._n_pending = 0
        self._ema: Optional[np.ndarray] = None
        self._B: Optional[np.ndarray] = None

    def push(self, rms, conc, domf, relpow: dict) -> np.ndarray:
        rms = np.atleast_2d(np.asarray(rms, float))
        if rms.shape[0] == 0:
            return np.zeros((0, len(FEATURE_NAMES)))
        chunk = (rms, np.atleast_2d(np.asarray(conc, float)), np.atleast_2d(np.asarray(domf, float)),
                 {k: np.atleast_2d(np.asarray(v, float)) for k, v in relpow.items()})
        if self._ema is None:
            self._pending.append(chunk)
            self._n_pending += rms.shape[0]
            if self._n_pending < INIT_EPOCHS:
                return np.zeros((0, len(FEATURE_NAMES)))
            rms = np.vstack([c[0] for c in self._pending])
            chunk = (rms, np.vstack([c[1] for c in self._pending]), np.vstack([c[2] for c in self._pending]),
                     {k: np.vstack([c[3][k] for c in self._pending]) for k in self._pending[0][3]})
            self._pending = []
            log_rms = np.log(np.maximum(rms, 1e-6))
            self._ema = np.median(log_rms[:INIT_EPOCHS], axis=0)
        rms, conc, domf, rp = chunk
        log_rms = np.log(np.maximum(rms, 1e-6))
        if self.loud_start is not None and (self._heard is None or len(self._heard) < 300):
            base = self._corrected(log_rms)
        else:
            base = causal_baseline(log_rms, init=self._ema)
            self._ema = ema_next(base[-1], log_rms[-1])
        self.last_base = base
        B_new = base_features(rms, conc, domf, rp, base)
        self._B = B_new if self._B is None else np.vstack([self._B, B_new])
        X = np.column_stack([self._B, context_features(self._B)])[-B_new.shape[0]:]
        if self._B.shape[0] > self._KEEP:
            self._B = self._B[-self._TRIM_TO:]
        return X

    def _corrected(self, log_rms: np.ndarray) -> np.ndarray:
        """Baseline of new epochs, one by one: each is compared with what was known before it."""
        base = np.empty_like(log_rms)
        for t, x in enumerate(log_rms):
            n = 0 if self._heard is None else len(self._heard)
            if INIT_EPOCHS < n < 300:
                first, all_ = np.median(self._heard[:INIT_EPOCHS], axis=0), np.median(self._heard, axis=0)
                if np.exp(np.median(first - all_)) >= self.loud_start:
                    self._ema = np.minimum(self._ema, all_)
            base[t] = self._ema
            self._ema = ema_next(base[t], x)
            if n < 300:
                self._heard = x[None] if n == 0 else np.vstack([self._heard, x])
        return base


# --- feature set v6 (increment 191): + regularity of every electrode and a second look without the loudest one -------------
V6_PROFILE = ["z_2nd", "z_4th", "z_q75", "z_median", "gamma_median", "gamma_max", "gamma_m15", "beta_median"]
V6_RHO = ["rho_max", "rho_top3", "rho_q75", "rho_median", "rho_frac", "rho_median_m10"]
V6_LONG = ["w_z_top3_m30", "w_coinv_m30", "w_rho_top3", "w_rho_top3_m10", "worst_excess"]
FEATURE_NAMES_V6 = FEATURE_NAMES + V6_PROFILE + V6_RHO + ["w_" + n for n in FEATURE_NAMES] + V6_LONG
V6_WORST_EPOCHS = 15       # the electrode left out: the loudest over the last 15 s


def _nan_causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    ok = np.isfinite(x)
    k = _causal_mean(ok.astype(float), n)
    return np.where(k > 1e-9, _causal_mean(np.where(ok, x, 0.0), n) / np.maximum(k, 1e-9), np.nan)


def featurize_v6(rms, conc, domf, relpow: dict, rho, base: np.ndarray) -> np.ndarray:
    """[n epochs, len(FEATURE_NAMES_V6)] from per-electrode arrays and the running baseline; causal, horizon 30 epochs."""
    n, ch = rms.shape
    z = np.log(np.maximum(rms, 1e-6)) - base
    B = base_features(rms, conc, domf, relpow, base)
    zs, rs = np.sort(z, axis=1)[:, ::-1], np.sort(rho, axis=1)[:, ::-1]
    g, be = relpow["gamma"], relpow["beta"]
    profile = [zs[:, min(1, ch - 1)], zs[:, min(3, ch - 1)], np.percentile(z, 75, axis=1), np.median(z, axis=1),
               np.median(g, axis=1), g.max(axis=1), _causal_mean(np.median(g, axis=1), 15), np.median(be, axis=1)]
    med = np.median(rho, axis=1)
    regular = [rs[:, 0], rs[:, :3].mean(axis=1), np.percentile(rho, 75, axis=1), med,
               np.where(np.isfinite(rho[:, 0]), (rho >= 0.6).mean(axis=1), np.nan), _nan_causal_mean(med, 10)]
    if ch > 2:
        loud = np.column_stack([_causal_mean(z[:, c], V6_WORST_EPOCHS) for c in range(ch)])
        keep = np.arange(ch)[None, :] != loud.argmax(axis=1)[:, None]
        cut = lambda a: a[keep].reshape(n, ch - 1)  # noqa: E731
        excess = loud.max(axis=1) - np.median(loud, axis=1)
    else:
        cut, excess = (lambda a: a), np.zeros(n)
    W = base_features(cut(rms), cut(conc), cut(domf), {k: cut(v) for k, v in relpow.items()}, cut(base))
    i = {k: j for j, k in enumerate(BASE_FEATURES)}
    wr = np.sort(cut(rho), axis=1)[:, ::-1][:, :3].mean(axis=1)
    long = [_causal_mean(W[:, i["z_top3"]], 30), _causal_mean(W[:, i["coinvolved_frac"]], 30), wr, _nan_causal_mean(wr, 10), excess]
    return np.column_stack([B, context_features(B), *profile, *regular, W, context_features(W), *long])


class StreamingFeaturizerV6:
    """Streaming source of ``featurize_v6``; the baseline is that of :class:`StreamingFeaturizer` (30-s warm-up, loud beginning)."""

    _KEEP = 96

    def __init__(self, loud_start: Optional[float] = None) -> None:
        self._v1 = StreamingFeaturizer(loud_start)
        self._tail: list[np.ndarray] | None = None
        self._wait: list[list[np.ndarray]] = []

    def push(self, rms, conc, domf, relpow: dict, rho) -> np.ndarray:
        names = ("delta", "theta", "alpha", "beta", "gamma")
        rows = [np.atleast_2d(np.asarray(a, float)) for a in (rms, conc, domf, *(relpow[k] for k in names), rho)]
        if rows[0].shape[0] == 0:
            return np.zeros((0, len(FEATURE_NAMES_V6)))
        self._wait.append(rows)
        if len(self._v1.push(rows[0], rows[1], rows[2], dict(zip(names, rows[3:8])))) == 0:
            return np.zeros((0, len(FEATURE_NAMES_V6)))
        rows = [np.vstack(p) for p in zip(*self._wait)] + [self._v1.last_base]
        self._wait = []
        n = len(rows[0])
        self._tail = rows if self._tail is None else [np.vstack([a, b]) for a, b in zip(self._tail, rows)]
        t = self._tail
        X = featurize_v6(t[0], t[1], t[2], dict(zip(names, t[3:8])), t[8], t[9])[-n:]
        self._tail = [a[-self._KEEP:] for a in t]
        return X


class StreamingFeaturizerV5:
    """Streaming twin of ``featurize(version=5)``: the v1 streaming featurizer plus the
    rhythmicity columns of the same epochs (queued until v1 emits their rows)."""

    def __init__(self) -> None:
        self._v1 = StreamingFeaturizer()
        self._rq: list[np.ndarray] = []
        self._hist: list[float] = []

    def push(self, rms, conc, domf, relpow: dict, rhythm) -> np.ndarray:
        R = np.atleast_2d(np.asarray(rhythm, float))
        if R.shape[0]:
            self._rq.extend(list(R))
        X = self._v1.push(rms, conc, domf, relpow)
        if X.shape[0] == 0:
            return np.zeros((0, len(FEATURE_NAMES_V5)))
        rows, self._rq = np.array(self._rq[:X.shape[0]]), self._rq[X.shape[0]:]
        return np.column_stack([X, rhythm_columns(rows, self._hist)])


class StreamingFeaturizerV2:
    """Streaming twin of ``featurize(version=2)``: the unchanged v1 streaming
    featurizer plus morphology columns with the same warm-up and EMA logic."""

    _KEEP = 256
    _TRIM_TO = 128

    def __init__(self) -> None:
        self._v1 = StreamingFeaturizer()
        self._pending: list[tuple] = []
        self._n_pending = 0
        self._ema: Optional[list[np.ndarray]] = None
        self._M: Optional[np.ndarray] = None

    def push(self, rms, conc, domf, relpow: dict, linelen, teager) -> np.ndarray:
        X1 = self._v1.push(rms, conc, domf, relpow)
        chunk = tuple(np.atleast_2d(np.asarray(a, float)) for a in (rms, linelen, teager))
        if chunk[0].shape[0] == 0:
            return np.zeros((0, len(FEATURE_NAMES_V2)))
        if self._ema is None:
            self._pending.append(chunk)
            self._n_pending += chunk[0].shape[0]
            if self._n_pending < INIT_EPOCHS:
                return np.zeros((0, len(FEATURE_NAMES_V2)))
            chunk = tuple(np.vstack([c[i] for c in self._pending]) for i in range(3))
            self._pending = []
            self._ema = [np.median(x[:INIT_EPOCHS], axis=0) for x in _morph_logs(*chunk)]
        logs = _morph_logs(*chunk)
        bases = [causal_baseline(x, init=e) for x, e in zip(logs, self._ema)]
        self._ema = [ema_next(b[-1], x[-1]) for b, x in zip(bases, logs)]
        M_new = morph_base(logs, bases)
        self._M = M_new if self._M is None else np.vstack([self._M, M_new])
        Mx = np.column_stack([self._M, morph_context(self._M)])[-M_new.shape[0]:]
        if self._M.shape[0] > self._KEEP:
            self._M = self._M[-self._TRIM_TO:]
        if X1.shape[0] != Mx.shape[0]:
            raise RuntimeError("v1/v2 streaming featurizers out of step")
        return np.column_stack([X1, Mx])


# ---------------------------------------------------------------------------
# logistic regression
# ---------------------------------------------------------------------------

@dataclass
class LogisticModel:
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    l2: float = 1.0
    meta: dict = field(default_factory=dict)

    def decision(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.scale
        return Z @ self.weights + self.bias

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.decision(X), -40, 40)))

    def to_json(self) -> dict:
        return {
            "type": "logistic_regression", "feature_names": self.feature_names,
            "mean": self.mean.round(8).tolist(), "scale": self.scale.round(8).tolist(),
            "weights": self.weights.round(8).tolist(), "bias": round(float(self.bias), 8),
            "l2": self.l2, "meta": self.meta,
        }

    @classmethod
    def from_json(cls, d: dict) -> "LogisticModel":
        if d.get("type") != "logistic_regression":
            raise ValueError("not a logistic_regression model")
        return cls(list(d["feature_names"]), np.asarray(d["mean"]), np.asarray(d["scale"]),
                   np.asarray(d["weights"]), float(d["bias"]), float(d.get("l2", 1.0)),
                   dict(d.get("meta", {})))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LogisticModel":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0,
                 sample_weight: Optional[np.ndarray] = None) -> LogisticModel:
    """Class-balanced L2 logistic regression on standardised features (L-BFGS)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-9] = 1.0
    Z = (X - mean) / scale
    n_pos, n_neg = max(1.0, y.sum()), max(1.0, (1 - y).sum())
    w_cls = np.where(y > 0.5, 0.5 * len(y) / n_pos, 0.5 * len(y) / n_neg)
    sw = w_cls * (sample_weight if sample_weight is not None else 1.0)
    sw = sw / sw.mean()
    n, d = Z.shape

    def loss_grad(theta):
        w, b = theta[:d], theta[d]
        m = Z @ w + b
        # stable log(1+exp(-y'm)) with y' in {-1, 1}
        ys = 2 * y - 1
        t = -ys * m
        lse = np.logaddexp(0.0, t)
        loss = np.sum(sw * lse) / n + 0.5 * l2 * np.dot(w, w) / n
        g_m = sw * (-ys) * (1.0 / (1.0 + np.exp(-np.clip(t, -40, 40)))) / n
        return loss, np.concatenate([Z.T @ g_m + l2 * w / n, [g_m.sum()]])

    res = minimize(loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500})
    return LogisticModel(list(FEATURE_NAMES[:d]) if d == len(FEATURE_NAMES) else [f"f{i}" for i in range(d)],
                         mean, scale, res.x[:d], float(res.x[d]), l2,
                         {"converged": bool(res.success), "n_train": int(n), "n_pos": int(y.sum())})


# ---------------------------------------------------------------------------
# gradient-boosted trees (trained with scikit-learn, evaluated in numpy)
# ---------------------------------------------------------------------------

@dataclass
class TreeEnsembleModel:
    """Additive tree ensemble (binary log-loss) stored as plain arrays.

    Training uses scikit-learn's HistGradientBoostingClassifier (optional ``ml``
    extra); :func:`export_hist_gbm` copies its trees into this JSON-serialisable
    form, and prediction here is pure numpy — identical to scikit-learn's
    ``predict_proba`` (tested) without a runtime dependency or pickled code.
    """

    feature_names: list[str]
    baseline: float
    trees: list[dict]  # each: feature, threshold, left, right, value, is_leaf, missing_left
    meta: dict = field(default_factory=dict)

    def decision(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        raw = np.full(X.shape[0], self.baseline)
        rows = np.arange(X.shape[0])
        for t in self.trees:
            feat, thr = t["_feature"], t["_threshold"]
            left, right, leaf = t["_left"], t["_right"], t["_is_leaf"]
            miss_left = t["_missing_left"]
            node = np.zeros(X.shape[0], dtype=np.int64)
            active = ~leaf[node]
            while active.any():
                n = node[active]
                x = X[rows[active], feat[n]]
                go_left = np.where(np.isnan(x), miss_left[n], x <= thr[n])
                node[active] = np.where(go_left, left[n], right[n])
                active = ~leaf[node]
            raw += t["_value"][node]
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.decision(X), -40, 40)))

    def __post_init__(self) -> None:
        for t in self.trees:  # cache numpy views for fast traversal
            t["_feature"] = np.asarray(t["feature"], dtype=np.int64)
            t["_threshold"] = np.asarray(t["threshold"], dtype=float)
            t["_left"] = np.asarray(t["left"], dtype=np.int64)
            t["_right"] = np.asarray(t["right"], dtype=np.int64)
            t["_value"] = np.asarray(t["value"], dtype=float)
            t["_is_leaf"] = np.asarray(t["is_leaf"], dtype=bool)
            t["_missing_left"] = np.asarray(t["missing_left"], dtype=bool)

    def to_json(self) -> dict:
        trees = [{k: v for k, v in t.items() if not k.startswith("_")} for t in self.trees]
        return {"type": "tree_ensemble", "feature_names": self.feature_names,
                "baseline": self.baseline, "trees": trees, "meta": self.meta}

    @classmethod
    def from_json(cls, d: dict) -> "TreeEnsembleModel":
        if d.get("type") != "tree_ensemble":
            raise ValueError("not a tree_ensemble model")
        return cls(list(d["feature_names"]), float(d["baseline"]),
                   [dict(t) for t in d["trees"]], dict(d.get("meta", {})))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), separators=(",", ":")) + "\n", encoding="utf-8")
        return path


def export_hist_gbm(clf, feature_names: list[str], meta: dict | None = None) -> TreeEnsembleModel:
    """Copy a fitted binary HistGradientBoostingClassifier into a TreeEnsembleModel."""
    trees = []
    for (pred,) in clf._predictors:
        nd = pred.nodes
        if np.any(nd["is_categorical"]):
            raise ValueError("categorical splits are not supported")
        trees.append({
            "feature": nd["feature_idx"].astype(int).tolist(),
            "threshold": [float(v) for v in nd["num_threshold"]],
            "left": nd["left"].astype(int).tolist(),
            "right": nd["right"].astype(int).tolist(),
            "value": [float(v) for v in nd["value"]],
            "is_leaf": nd["is_leaf"].astype(bool).tolist(),
            "missing_left": nd["missing_go_to_left"].astype(bool).tolist(),
        })
    base = float(np.ravel(clf._baseline_prediction)[0])
    return TreeEnsembleModel(list(feature_names), base, trees, dict(meta or {}))


def load_model(path: str | Path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("type") == "tree_ensemble":
        return TreeEnsembleModel.from_json(d)
    return LogisticModel.from_json(d)


# ---------------------------------------------------------------------------
# probabilities -> events
# ---------------------------------------------------------------------------

SMOOTH_EPOCHS = 5


def probability_runs(p: np.ndarray, threshold: float, min_epochs: int,
                     smooth: int = SMOOTH_EPOCHS) -> list[tuple[int, int, float]]:
    """Runs [a, b) of epochs whose causally smoothed probability ≥ threshold,
    at least ``min_epochs`` long; returns (a, b, mean_probability)."""
    if p.size == 0:
        return []
    ps = _causal_mean(p, smooth)
    on = ps >= threshold
    d = np.diff(on.astype(np.int8))
    starts = list(np.where(d == 1)[0] + 1)
    stops = list(np.where(d == -1)[0] + 1)
    if on[0]:
        starts = [0] + starts
    if on[-1]:
        stops = stops + [on.size]
    return [(int(a), int(b), float(p[a:b].mean())) for a, b in zip(starts, stops) if b - a >= min_epochs]


@dataclass
class MLDetectorConfig:
    threshold: float = 0.9
    min_epochs: int = 5
    status_threshold: float | None = None   # increment 46, rule T (None: previous behaviour)
    status_min_epochs: int = 15
    loud_start: float | None = None         # increment 186: see _loud_start_runs (None: off)
    loud_start_max_epochs: int = 2700       # checked on routine length only


class MLIctalDetector(Detector):
    """Layer-4 detector wrapping a trained :class:`LogisticModel`."""

    code = "ictal_ml"
    group = "ictal"

    def __init__(self, model, cfg: MLDetectorConfig | None = None):
        self.model = model
        self.cfg = cfg or MLDetectorConfig()

    def _loud_start_runs(self, features, found) -> list[tuple]:
        """Increment 186 (D236): in a routine-length recording with a loud beginning, what only the quieter reference finds.
        Such events are for review only: as a replacement this reference gave too many false red alarms."""
        rms = features.epoch_rms
        if self.cfg.loud_start is None or len(rms) >= self.cfg.loud_start_max_epochs or loud_start_ratio(rms) < self.cfg.loud_start:
            return []
        X = featurize(features, loud_start=self.cfg.loud_start)
        runs = probability_runs(self.model.predict_proba(X), self.cfg.threshold, self.cfg.min_epochs)
        return [(a, b, pm, X, True) for a, b, pm in runs if not any(a < r[1] and b > r[0] for r in found)]

    def detect(self, sig, features, thresholds, artifacts=None) -> list[Event]:
        X = featurize(features)
        if X.shape[0] == 0:
            return []
        p = self.model.predict_proba(X)
        times = np.asarray(features.epoch_times, float)
        z_idx = FEATURE_NAMES.index("z_top3")
        out = []
        high = (probability_runs(p, self.cfg.status_threshold, self.cfg.status_min_epochs)
                if self.cfg.status_threshold is not None else None)
        found = [(a, b, pm, X, False) for a, b, pm in probability_runs(p, self.cfg.threshold, self.cfg.min_epochs)]
        for a, b, pm, X, added in sorted(found + self._loud_start_runs(features, found), key=lambda r: r[0]):
            rms = np.asarray(features.epoch_rms)[a:b]
            base = np.median(np.asarray(features.epoch_rms), axis=0) + 1e-9
            involved = [features.eeg_channels[i] for i in np.where((rms / base).mean(axis=0) > 1.5)[0]]
            ru, uz = self.labels(self.code)
            out.append(Event(
                code=self.code, label_ru=ru, label_uz=uz, group=self.group,
                localization=Localization(channels=involved),
                t_start=float(times[a]), t_end=float(times[b - 1]),
                confidence=float(np.clip(pm, 0.5, 0.99)),
                evidence=[
                    EventEvidence(feature="ml_probability", value=round(pm, 3),
                                  reference=f">= {self.cfg.threshold} for >= {self.cfg.min_epochs} epochs"),
                    EventEvidence(feature="amplitude_vs_own_baseline_log", value=round(float(X[a:b, z_idx].mean()), 3),
                                  note="log RMS above the channel's 5-min baseline (top-3 channels)"),
                ],
                metadata={"model": self.model.meta.get("name", "ictal_lr"), "n_epochs": b - a,
                          # rule T: the high-confidence parts of this event (empty list: none) -
                          # only these count toward the critical status finding
                          **({"status_intervals": [[float(times[c]), float(times[d - 1])]
                                                   for c, d, _ in high if c < b and d > a and not added]}
                             if high is not None else {}),
                          **({"loud_start": True, "review_candidate": "loud_start"} if added else {})},
            ))
        return out
