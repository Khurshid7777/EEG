"""Heart rate from the ECG channel, next to the EEG (increment 163, second version).

Beats: two moving averages on the squared 8-20 Hz signal (Elgendi 2013). The rate of a 10-s stretch is the number of intervals over the
time they take, as it is counted at the bedside, so it also holds for an uneven rhythm. A stretch is readable when a second, different
finder of beats agrees with the first one (the idea of Li, Mark, Clifford 2008), the beats look alike and there is no long gap.
An unreadable stretch gives no number, never a guess."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

FS = 200.0
WIN_S, STEP_S = 10.0, 5.0
QRS_S, BEAT_S = 0.097, 0.611          # Elgendi 2013
REFRACTORY_S = 0.25
MIN_BPM, MAX_BPM = 30.0, 230.0        # a seizure can drive the heart faster than the usual limit of 180
MAX_GAP_S, MIN_LIKENESS = 3.0, 0.50
SAME_S, MIN_AGREE = 0.10, 0.95        # the two finders: same beat within this time, in this share of the beats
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


def _by_slope(x: np.ndarray) -> np.ndarray:
    """The second finder: peaks of the smoothed slope of the 5-25 Hz signal, against the usual height of a beat around them."""
    d = np.abs(np.gradient(sosfiltfilt(butter(2, (5.0, 25.0), "bandpass", fs=FS, output="sos"), x)))
    m = int(2 * FS)                                       # two seconds hold at least one beat at 30 per minute

    def heights(v):
        return np.array([v[i:i + m].max() for i in range(0, max(1, len(v) - m // 2), m)])

    e = uniform_filter1d(np.minimum(d, 3 * np.median(heights(d)) + 1e-12), 21)
    h = heights(e)
    usual = np.array([np.median(h[max(0, i - 5):i + 6]) for i in range(len(h))])
    k = np.flatnonzero((e == maximum_filter1d(e, 51)) & (e > 0))
    return k[e[k] >= .4 * usual[np.minimum(k // m, len(h) - 1)]] / FS


def _agree(a: np.ndarray, b: np.ndarray) -> float:
    if not len(a) or not len(b):
        return 0.0
    return 2 * int((np.abs(a[:, None] - b[None]).min(1) <= SAME_S).sum()) / (len(a) + len(b))


def rate(ecg: np.ndarray, fs: float) -> dict:
    """{"t": centres of the 10-s stretches, every 5 s; "bpm": rate there, nan where the ECG cannot be read}."""
    x = _at_200(ecg, fs)
    n = int((len(x) / FS - WIN_S) // STEP_S) + 1
    if n < 1:
        return {"t": np.empty(0), "bpm": np.empty(0)}
    t, bpm, b = np.arange(n) * STEP_S + WIN_S / 2, np.full(n, np.nan), beats(x, FS)
    if len(b) < 3:
        return {"t": t, "bpm": bpm}
    c, y = _by_slope(x), sosfiltfilt(butter(2, (1.0, 40.0), "bandpass", fs=FS, output="sos"), x)
    for i in range(n):
        lo, hi = i * STEP_S, i * STEP_S + WIN_S
        here, other = (v[np.searchsorted(v, lo):np.searchsorted(v, hi)] for v in (b, c))
        if len(here) < 3:
            continue
        rr = np.diff(here)
        v = 60.0 * len(rr) / (here[-1] - here[0])
        if max(rr.max(), here[0] - lo, hi - here[-1]) <= MAX_GAP_S and MIN_BPM <= v <= MAX_BPM and _agree(here, other) >= MIN_AGREE \
                and _alike(y, here, float(np.median(rr))) >= MIN_LIKENESS:
            bpm[i] = v
    return {"t": t, "bpm": bpm}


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


def rise(track: dict, t0: float, t1: float, first: float | None = None) -> dict:
    """What the heart did around a mark: {"state": "rise" | "steady" | "unreadable", "before", "peak"} (beats per minute).
    `first`: start of the earliest of several alarms in a row; the rate "before" is taken there.

    A rise that is seen counts even if movement hides a part of the stretch; "steady" needs most of it to be readable."""
    t, v = track["t"], track["bpm"]
    b0 = t0 if first is None else first
    pre = v[(t >= b0 - BEFORE_S[0]) & (t <= b0 - BEFORE_S[1])]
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


MARKS = ("ictal_rhythm", "ictal_ml", "seizure", "status_epilepticus")          # events and alarms next to which the heart rate is told
MAX_BINS = 720


OLDEST_S = 600.0                       # the rate before the first of several alarms in a row is used this long (increment 165)


def at_alarms(track: dict, alarms, end: float | None = None) -> list[dict]:
    """`rise` at the alarms of the monitor [(start, end)], in their order. Two more states: "pending", the stretch that is judged is not
    recorded yet (`end`: the time reached by a running monitor), and "no_before", nothing to compare with: the recording has just begun or
    the alarms go on for long. An alarm soon after another one is compared with the rate before the first of them: the reminder of a long
    seizure would otherwise be compared with the seizure itself. "final": the answer will not change any more."""
    out, first, last = [None] * len(alarms), None, -np.inf
    for i in sorted(range(len(alarms)), key=lambda i: alarms[i][0]):
        t0, t1 = alarms[i]
        if t0 - BEFORE_S[0] >= last:
            first = t0
        last = max(last, t1)
        base = first if t0 - first <= OLDEST_S else None
        pre = 0 if base is None else int(((track["t"] >= base - BEFORE_S[0]) & (track["t"] <= base - BEFORE_S[1])).sum())
        final = end is None or end >= min(t1 + AROUND_S[1], t0 + LONGEST_S) + WIN_S / 2
        r = rise(track, t0, t1, base) if pre >= MIN_BEFORE else {"state": "no_before", "before": None, "peak": None}
        if not final and r["state"] in ("steady", "unreadable"):
            r["state"] = "pending"
        out[i] = r | {"final": final}
    return out


def lane(signal: np.ndarray, channels, fs: float, marks=(), alarms=(), end: float | None = None) -> dict | None:
    """Heart rate on the time axis of the pages, and what it did at the marks [(start, end, code)] and at the alarms [(start, end)];
    None without an ECG channel."""
    i = next((k for k, n in enumerate(channels) if n.upper() in ("ECG", "EKG")), None)
    if i is None:
        return None
    tr = rate(signal[i], fs)
    if not len(tr["t"]):
        return None
    per = int(np.ceil(len(tr["t"]) / MAX_BINS))
    lo, hi = [], []
    for k in range(0, len(tr["t"]), per):
        v = tr["bpm"][k:k + per]
        v = v[np.isfinite(v)]
        lo.append(round(float(v.min())) if len(v) else None)
        hi.append(round(float(v.max())) if len(v) else None)
    ok = np.isfinite(tr["bpm"])
    return {"bin_s": per * STEP_S, "t0": float(tr["t"][0] - STEP_S / 2), "lo": lo, "hi": hi, "readable": round(float(ok.mean()), 3),
            "median": round(float(np.nanmedian(tr["bpm"]))) if ok.any() else None,
            "now": round(float(tr["bpm"][-1])) if ok[-1] else None,
            "marks": [{"code": c, "t0": round(float(a), 1), **rise(tr, a, b)} for a, b, c in marks], "alarms": at_alarms(tr, alarms, end)}
