"""Heart rate from the ECG channel, next to the EEG (increment 163).

Beats: two moving averages on the squared 8-20 Hz signal (Elgendi 2013). A stretch of 10 s is readable by the published rules of
Orphanidou 2015 (no long gaps, beats that look alike), with one change: instead of "no interval more than 2.2 times another", most
of the stretch must be made of intervals close to the usual one, so that a single extra or missed beat does not hide the rate.
An unreadable stretch gives no number, never a guess."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

FS = 200.0
WIN_S, STEP_S = 10.0, 5.0
QRS_S, BEAT_S = 0.097, 0.611          # Elgendi 2013
REFRACTORY_S = 0.25
MIN_BPM, MAX_BPM = 30.0, 230.0        # Orphanidou stops at 180; a seizure can drive the heart faster
MAX_GAP_S, MIN_LIKENESS = 3.0, 0.66
EVEN, MIN_EVEN = 0.25, 0.70          # share of the time in intervals within 25% of the median one
MIN_SIZE = 0.35                       # a peak smaller than this part of its neighbours is no beat

BEFORE_S = (120.0, 30.0)              # the rate before a mark: this long before its start
MIN_BEFORE = 4                        # ... in at least this many readable stretches
AROUND_S = (30.0, 60.0)               # the highest rate: from 30 s before the start to 60 s after the end
LONGEST_S = 180.0                     # ... but no further than this from the start
RISE_BPM = 20.0                       # tachycardia with a seizure, as counted in Bhagubai 2023


def _at_200(ecg: np.ndarray, fs: float) -> np.ndarray:
    x = np.nan_to_num(np.asarray(ecg, float))
    if abs(fs - FS) < 1e-6:
        return x
    from fractions import Fraction

    r = Fraction(FS / fs).limit_denominator(1000)
    return resample_poly(x, r.numerator, r.denominator)


def beats(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Times of the heartbeats in seconds."""
    x = _at_200(ecg, fs)
    if len(x) < 5 * FS or np.std(x) < 1e-9:
        return np.empty(0)
    q = sosfiltfilt(butter(3, (8.0, 20.0), "bandpass", fs=FS, output="sos"), x)
    lim = 20 * np.median(np.abs(q)) + 1e-12              # one electrode knock must not hide the beats around it
    e = np.clip(q, -lim, lim) ** 2
    ma_qrs, ma_beat = uniform_filter1d(e, int(QRS_S * FS) | 1), uniform_filter1d(e, int(BEAT_S * FS) | 1)
    on = ma_qrs > ma_beat + .08 * uniform_filter1d(e, int(10 * FS) | 1)
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    out: list[int] = []
    for a, b in edges.reshape(-1, 2):
        if b - a < int(QRS_S * FS):
            continue
        k = a + int(np.argmax(np.abs(q[a:b])))
        if out and k - out[-1] < REFRACTORY_S * FS:
            if abs(q[k]) > abs(q[out[-1]]):
                out[-1] = k
        else:
            out.append(k)
    k = np.asarray(out, int)
    if len(k) > 4:                                        # small peaks between the beats: noise or a T wave
        size = np.abs(q[k])
        usual = np.array([np.percentile(size[max(0, i - 7):i + 8], 70) for i in range(len(k))])
        k = k[size >= MIN_SIZE * usual]
    return k / FS


def rate(ecg: np.ndarray, fs: float) -> dict:
    """{"t": centres of the 10-s stretches, every 5 s; "bpm": rate there, nan where the ECG cannot be read}."""
    x = _at_200(ecg, fs)
    n = int((len(x) / FS - WIN_S) // STEP_S) + 1
    if n < 1:
        return {"t": np.empty(0), "bpm": np.empty(0)}
    b = beats(x, FS)
    y = sosfiltfilt(butter(2, (1.0, 40.0), "bandpass", fs=FS, output="sos"), x) if len(b) else x
    t, bpm = np.arange(n) * STEP_S + WIN_S / 2, np.full(n, np.nan)
    for i in range(n):
        lo, hi = i * STEP_S, i * STEP_S + WIN_S
        here = b[np.searchsorted(b, lo):np.searchsorted(b, hi)]
        if len(here) < 4 or here[0] - lo > MAX_GAP_S or hi - here[-1] > MAX_GAP_S:
            continue
        rr = np.diff(here)
        usual = _usual(rr)
        even = np.abs(rr - usual) <= EVEN * usual
        if rr.max() > MAX_GAP_S or rr[even].sum() < MIN_EVEN * rr.sum():
            continue
        v = 60.0 / usual
        if MIN_BPM <= v <= MAX_BPM and _alike(y, here[np.r_[even, False] | np.r_[False, even]], usual) >= MIN_LIKENESS:
            bpm[i] = v
    return {"t": t, "bpm": bpm}


def _usual(rr: np.ndarray) -> float:
    """The interval that fills the most time, not the most frequent one: extra peaks make many short intervals."""
    o = np.argsort(rr)
    return float(rr[o][np.searchsorted(np.cumsum(rr[o]), rr.sum() / 2)])


def _alike(y: np.ndarray, at: np.ndarray, rr: float) -> float:
    h = int(min(rr / 2, .4) * FS)
    k = np.round(at * FS).astype(int)
    k = k[(k >= h) & (k + h < len(y))]
    if len(k) < 3:
        return 0.0
    cut = y[k[:, None] + np.arange(-h, h + 1)]
    cut = cut - cut.mean(1, keepdims=True)
    mean = cut.mean(0)
    return float(np.mean(cut @ mean / (np.linalg.norm(cut, axis=1) * np.linalg.norm(mean) + 1e-12)))


def rise(track: dict, t0: float, t1: float) -> dict:
    """What the heart did around a mark: {"state": "rise" | "steady" | "unreadable", "before", "peak"} (beats per minute).

    A rise that is seen counts even if movement hides a part of the stretch; "steady" needs most of it to be readable."""
    t, v = track["t"], track["bpm"]
    pre = v[(t >= t0 - BEFORE_S[0]) & (t <= t0 - BEFORE_S[1])]
    dur = v[(t >= t0 - AROUND_S[0]) & (t <= min(t1 + AROUND_S[1], t0 + LONGEST_S))]
    if np.isfinite(pre).sum() >= MIN_BEFORE and len(dur) > 1:
        before = float(np.nanmedian(pre))
        held = np.minimum(dur[1:], dur[:-1])              # in two stretches in a row: one odd stretch is no rise
        peak = float(np.nanmax(held)) if np.isfinite(held).any() else float("nan")
        if peak - before >= RISE_BPM:
            return {"state": "rise", "before": round(before), "peak": round(peak)}
        if np.isfinite(dur).mean() >= .5 and np.isfinite(peak):
            return {"state": "steady", "before": round(before), "peak": round(peak)}
    return {"state": "unreadable", "before": None, "peak": None}
