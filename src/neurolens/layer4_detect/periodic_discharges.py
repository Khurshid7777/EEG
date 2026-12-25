"""Periodic discharges, second detector (increment 156, D206: routine EEG; increment 157: long-term recordings, piece by piece).

The first one (``periodic.py``) looks for sharp bends between neighbouring samples; it sees heartbeats and misses waves of
ordinary width (3% of imitated discharges, increment 155). This one looks for a *shape that repeats*:

1. the heartbeat is found over the whole recording (narrow, wide field, steady rate; or the ECG channel) and subtracted;
2. in 16 s windows sharp waves of several widths are compared with each other; the shapes that repeat become templates;
3. the places matching a template are joined into the best chain with a steady interval of 0.4-2.3 s, one missing discharge
   allowed, for at least 10 s (ACNS 2021);
4. a frozen tree model scores the chain from its regularity, likeness, field, the rest between the discharges and the state
   of the recording around it. It was trained on imitations (drawn shapes, and real interictal discharges of the Beijing
   vepiset patients placed periodically into normal recordings) against normal NMT recordings.

Two thresholds are frozen with the model: ``critical`` and ``review``.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, find_peaks, oaconvolve, resample_poly, sosfiltfilt

from ..contracts.events import AcnsModifiers, Event, EventEvidence, Localization
from ..layer1_ingest.electrodes import is_eeg_channel
from .base import LABELS

FS = 128.0
CHANNELS = ("FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T3", "C3", "CZ", "C4", "T4", "T5", "P3", "PZ", "P4", "T6", "O1", "O2")
_NAMES = {c: c.capitalize() if c[:2] == "FP" else c.replace("Z", "z") for c in CHANNELS}
_LEFT, _MID, _RIGHT = (np.array([CHANNELS.index(c) for c in g.split()]) for g in
                       ("FP1 F7 F3 T3 C3 T5 P3 O1", "FZ CZ PZ", "FP2 F8 F4 T4 C4 T6 P4 O2"))
_SIDES = (np.r_[_LEFT, _MID], np.r_[_RIGHT, _MID])
_PAIRS = ("FP1-F7 F7-T3 T3-T5 T5-O1 FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F8 F8-T4 T4-T6 T6-O2 FP2-F4 F4-C4 C4-P4 P4-O2 F7-F3 F3-FZ "
          "FZ-F4 F4-F8 T3-C3 C3-CZ CZ-C4 C4-T4 T5-P3 P3-PZ PZ-P4 P4-T6 FZ-CZ CZ-PZ FP1-FP2 O1-O2")
_ADJ = np.zeros((19, 19))
for _p in _PAIRS.split():
    _a, _b = (CHANNELS.index(c) for c in _p.split("-"))
    _ADJ[_a, _b] = _ADJ[_b, _a] = 1

WIN_S, HOP_S, MIN_DURATION_S, MAX_HZ = 16.0, 4.0, 10.0, 2.6
_PRE, _POST = int(.11 * FS), int(.17 * FS)                   # template: 0.11 s before the peak, 0.17 s after
_LEN = _PRE + _POST + 1
_PERIODS = np.exp(np.linspace(np.log(.4), np.log(2.3), 12))
_BAND = butter(2, [2.0, 30], btype="band", fs=FS, output="sos")
_WIDE_BAND = butter(2, [1.0, 40], btype="band", fs=FS, output="sos")
_HEART_BAND = butter(2, [8, 40], btype="band", fs=FS, output="sos")

FEATURES = ("log_n", "interval_cv", "missing_share", "score_per_discharge", "log_score", "extra_share", "strong_extra_share",
            "match", "match_low", "match_between", "match_contrast", "log_quiet", "log_snr", "log_width", "log_z", "log_amplitude",
            "alpha_share", "log_front", "channel_share", "log_hz", "opposite_between", "amplitude_cv", "big_between",
            "field_neighbour", "field_smooth", "log_rest", "log_worst")


def _ricker(width_s: float) -> np.ndarray:
    s = width_s / 2.355 * 1.4
    t = np.arange(-int(4 * s * FS) - 1, int(4 * s * FS) + 2) / FS
    k = (1 - t ** 2 / s ** 2) * np.exp(-t ** 2 / 2 / s ** 2)
    return k / np.sqrt((k ** 2).sum())


_KERNELS = [_ricker(w) for w in (.045, .08, .13)]


# -- heartbeat ------------------------------------------------------------
def width_ms(shape: np.ndarray) -> tuple[float, int]:
    """Mean shape (channels, samples) -> (width of its main wave at half height on the strongest channel, that channel)."""
    ch = int(np.argmax(np.ptp(shape, axis=1)))
    v = shape[ch] - np.median(shape[ch])
    pk = int(np.argmax(np.abs(v)[3:-3])) + 3
    g = v * np.sign(v[pk])
    half, i, j = g[pk] / 2, pk, pk
    while i > 0 and g[i] > half:
        i -= 1
    while j < g.size - 1 and g[j] > half:
        j += 1
    a = i + (half - g[i]) / (g[i + 1] - g[i] + 1e-9) if g[i] <= half else i
    b = j - (half - g[j]) / (g[j - 1] - g[j] + 1e-9) if g[j] <= half else j
    return float((b - a) / FS * 1000), ch


def _match_long(y: np.ndarray, shape: np.ndarray) -> np.ndarray:
    n = shape.shape[1]
    num = sum(oaconvolve(y[c], shape[c, ::-1], mode="valid") for c in range(len(shape)))
    e = np.cumsum(np.pad((y ** 2).sum(0), (1, 0)))
    return num / np.sqrt((e[n:] - e[:-n]) * (shape ** 2).sum() + 1e-9)


def _steady_seconds(p: np.ndarray, lo: float, hi: float) -> float:
    d = np.diff(p) / FS
    ok = np.zeros(d.size, bool)
    for i in range(d.size):
        m = np.median(d[max(0, i - 4):i + 5])
        ok[i] = lo <= 1 / m <= hi and abs(d[i] - m) < .15 * m
    return float(d[ok].sum())


def beat_shape(x: np.ndarray, p: np.ndarray) -> dict | None:
    """What the average "beat" looks like in the unfiltered EEG (1-40 Hz): ``width_ms`` of its spike at half height; ``sides``, the mean
    deflection of the weaker half of the head over that of the stronger one, with a minus when the signs differ; ``after``, the slow wave
    behind the spike over the spike; ``uneven``, the spread of the size from beat to beat beyond the noise."""
    a, b, h = int(.2 * FS), int(.45 * FS), int(.07 * FS)
    p = np.asarray(p)
    p = p[(p >= a) & (p + b + 1 < x.shape[1])]
    if p.size < 15:
        return None
    y = sosfiltfilt(_WIDE_BAND, x, axis=1)
    seg = np.stack([y[:, q - a:q + b + 1] for q in p])
    m = np.median(seg, 0)
    m = m - np.median(m, 1, keepdims=True)
    spike = slice(a - h, a + h + 1)
    size = np.ptp(m[:, spike], axis=1)
    ch = int(np.argmax(size))
    k = int(np.argmax(np.abs(m[ch, spike]))) + a - h
    g, i, j = m[ch] * np.sign(m[ch, k]), k, k
    while i > 0 and g[i] > g[k] / 2:
        i -= 1
    while j < g.size - 1 and g[j] > g[k] / 2:
        j += 1
    lo = i + (g[k] / 2 - g[i]) / (g[i + 1] - g[i] + 1e-9) if g[i] <= g[k] / 2 else i
    hi = j - (g[k] / 2 - g[j]) / (g[j - 1] - g[j] + 1e-9) if g[j] <= g[k] / 2 else j
    own = size >= .45 * size[ch]
    t = m[own][:, spike] - m[own][:, spike].mean(1, keepdims=True)
    at = np.linspace(h, x.shape[1] - h - 1, 400).astype(int)                        # the same measure anywhere: the noise
    beats, noise = ((c * t).sum((1, 2)) / ((t ** 2).sum() + 1e-9) for c in (seg[:, own][:, :, spike], np.stack([y[own, q - h:q + h + 1] for q in at])))
    left, right = m[_LEFT, k].mean(), m[_RIGHT, k].mean()
    small, large = sorted((abs(left), abs(right)))
    return {"width_ms": float((hi - lo) / FS * 1000), "sides": float(np.sign(left * right) * small / (large + 1e-9)),
            "after": float(np.abs(m[:, a + int(.1 * FS):a + int(.36 * FS)]).max() / (np.abs(m[:, spike]).max() + 1e-9)),
            "uneven": float(np.sqrt(max(beats.var() - noise.var(), 0)))}


# Off: the check below did not pass (increment 159, D208). It finds continuous discharges more often, but loses the pulse of infants.
CHECK_BEAT = False


def discharge_not_beat(s: dict) -> float:
    """> 0: this steady "beat" (see ``beat_shape``) is a train of periodic discharges. A heartbeat has a narrow spike of one and the same
    size, opposite in sign on the two sides of the head, with next to no slow wave. Logistic regression on 160 heartbeats of normal NMT
    recordings, 43 of long-term Siena recordings (weight 0.35) and 60 imitated trains, rounded (increment 159, amendment 1: how far the
    beat is seen over the head differs between the databases and is left out)."""
    return float(3 + 4 * np.log(s["width_ms"] / 25) + 2.8 * s["sides"] + 1.7 * np.log(s["after"] + .05) + 2 * min(s["uneven"], 1))


def find_heartbeat(x: np.ndarray, band: tuple[float, float]) -> np.ndarray | None:
    """Heartbeat positions (samples) from the EEG itself: a narrow shape at a cardiac rate through half of the recording.
    In 14 of 19 Beijing recordings with an ECG channel the beat is 17-25 ms wide at half height (too faint in the rest).
    Known fault: periodic discharges that fill the recording at a cardiac rate can be taken for the beat when there is no readable ECG
    channel; ``discharge_not_beat`` is to tell them apart and is switched off (``CHECK_BEAT``)."""
    y = sosfiltfilt(_HEART_BAND, x, axis=1)
    n, (lo, hi) = y.shape[1], band
    g, h, w, lag = np.sqrt((y ** 2).mean(0)), int(.06 * FS), int(10 * FS), np.arange(-2, 3)
    seeds = []
    for s in np.linspace(0, max(0, n - w - 1), 12).astype(int):
        yy, gg = y[:, s:s + w], g[s:s + w]
        p, _ = find_peaks(gg[h + 2:-h - 3], distance=int(.25 * FS))
        p = p + h + 2
        p = p[np.argsort(-gg[p])[:30]]
        if p.size < 6:
            continue
        c, k = _alike(yy, p, lag, np.arange(-h, h + 1))
        free = np.ones(p.size, bool)
        for _ in range(2):
            mem = _largest_group(c >= .5, free)
            if mem is None or mem[1].size < 5:
                break
            seeds.append((mem[1].size, np.median(np.stack([yy[:, v - h:v + h + 1] for v in p[mem[1]] + lag[k[mem[0], mem[1]]]]), 0)))
            free[mem[1]] = False
    if not seeds:
        return None
    shapes = [t for _, t in sorted(seeds, key=lambda a: -a[0])[:10]]
    part = int(40 * FS)
    parts = [y] if n < 150 * FS else [y[:, a:a + part] for a in np.linspace(0, n - part - 1, 4).astype(int)]

    def peaks(q, t, height=.45):
        return find_peaks(_match_long(q, t), height=height, distance=int(.8 / hi * FS))[0]

    def cover(t):
        return sum(_steady_seconds(peaks(q, t), lo, hi) for q in parts) / sum(q.shape[1] / FS for q in parts)

    first = [cover(t) for t in shapes]
    order = np.argsort(first)[::-1]

    def refined(t):
        for _ in range(2):
            cut = [q[:, v:v + 2 * h + 1] for q in parts for v in peaks(q, t)]
            if len(cut) < 15:
                break
            t = np.median(np.stack(cut), 0)
        return cover(t), t

    for group in (order[:2], order[2:5]):                               # the next ones only when a train was found in the place of the beat
        discharges = False
        for c, t in sorted((refined(shapes[k]) for k in group), key=lambda a: -a[0]):
            wd = width_ms(t)[0]
            if not (c >= .5 and wd <= 40 or c >= .4 and wd <= 30):
                if not discharges:
                    return None
                continue
            p = peaks(y, t, .35) + h
            s = beat_shape(x, p) if CHECK_BEAT else None
            if s is None or discharge_not_beat(s) <= 0:
                return p
            discharges = True
    return None


def subtract_heartbeat(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Remove the local average beat (41 beats around) with its own size from every beat."""
    a, b = int(.07 * FS), int(.09 * FS)
    p = np.array([q for q in p if q - a >= 0 and q + b + 1 < x.shape[1]])
    if p.size < 20:
        return x
    x = x.copy()
    seg = np.stack([x[:, q - a:q + b + 1] for q in p])
    line = np.linspace(0, 1, a + b + 1)
    seg = seg - (seg[:, :, :1] * (1 - line) + seg[:, :, -1:] * line)
    taper = np.ones(a + b + 1)
    taper[:3] = np.linspace(.25, 1, 3)
    taper[-3:] = taper[:3][::-1]
    for i, q in enumerate(p):
        t = np.median(seg[max(0, i - 20):i + 21], 0)
        x[:, q - a:q + b + 1] -= t * np.clip((seg[i] * t).sum() / ((t ** 2).sum() + 1e-9), .3, 1.7) * taper
    return x


# -- repeating shapes -------------------------------------------------------
def _alike(y, p, lag, around):
    """Similarity of every pair of peaks (best over small shifts) and the shift."""
    z = y[:, p[:, None, None] + lag[None, :, None] + around[None, None]]
    z = z - z.mean(3, keepdims=True) if around.size > 20 else z
    z = z.transpose(1, 2, 0, 3).reshape(p.size, lag.size, -1)
    z = z / (np.linalg.norm(z, axis=2, keepdims=True) + 1e-9)
    c = np.einsum("ik,jlk->ijl", z[:, lag.size // 2], z, optimize=True)
    return c.max(2), c.argmax(2)


def _largest_group(near, free):
    m = near & free[None] & free[:, None]
    k = int(m.sum(1).argmax())
    return (k, np.where(m[k])[0]) if m[k].any() else None


def _chain(t, r, period, tol=.33, miss_cost=.6, r0=.45):
    """Best chain of matches (times ``t``, likeness ``r``) with this interval: a sum of likeness, less what the chain passes
    over, uneven intervals and missing discharges -> (score, indices, missing)."""
    m, t, w = len(t), t.tolist(), np.maximum(0., (r - r0) / .25)
    q, w = np.r_[0., np.cumsum(w)].tolist(), w.tolist()
    lo, hi, lo2, hi2 = period * (1 - tol), period * (1 + tol), 2 * period * (1 - .6 * tol), 2 * period * (1 + .6 * tol)
    total, prev, gap = [0.] * m, [-1] * m, [0] * m
    for i in range(m):
        best, j = 0., i - 1
        while j >= 0:
            d = t[i] - t[j]
            if d > hi2:
                break
            if lo <= d <= hi:
                v = total[j] - 1.2 * abs(d / period - 1)
            elif lo2 <= d:
                v = total[j] - miss_cost
            else:
                j -= 1
                continue
            v -= .8 * (q[i] - q[j + 1])
            if v > best:
                best, prev[i], gap[i] = v, j, 0 if d <= hi else 1
            j -= 1
        total[i] = best + w[i]
    i = int(np.argmax(total))
    score, path, missing = total[i], [], 0
    while i >= 0:
        path.append(i)
        missing += gap[i]
        i = prev[i]
    return score, path[::-1], missing


def chains(x: np.ndarray, first: int = 0) -> list[dict]:
    """All chains of a repeating sharp shape in the recording (19 channels in ``CHANNELS`` order, uV, 128 Hz). ``first``: only in the
    windows from this sample on; what comes before still sets the background (the monitor, increment 161)."""
    y = sosfiltfilt(_BAND, x, axis=1)
    sharp = np.zeros_like(y)
    for k in _KERNELS:
        r = np.abs(oaconvolve(y, k[None], mode="same", axes=1))
        sharp = np.maximum(sharp, r / (np.median(r, axis=1, keepdims=True) / .6745 + 1e-6))
    n = y.shape[1]
    w = min(int(WIN_S * FS), n)
    if w < int(MIN_DURATION_S * FS):
        return []
    nf = int(2 ** np.ceil(np.log2(w + _LEN)))
    height = np.stack([np.sort(sharp[ix], 0)[-3:].mean(0) for ix in _SIDES])
    background, lag, around, out = np.median(np.abs(y), axis=1) / .6745 + 1e-6, np.arange(-3, 4), np.arange(-_PRE, _POST + 1), []
    for s in np.arange(first, max(1, n - w + 1), int(HOP_S * FS)):
        yy, shapes, masks = y[:, s:s + w], [], []
        for g, ix in zip(height, _SIDES):
            gg = g[s:s + w]
            p, _ = find_peaks(gg[_PRE + 3:w - _POST - 4], distance=int(.2 * FS))
            p = p + _PRE + 3
            p = p[gg[p] > 2.2]
            if p.size < 5:
                continue
            p = p[np.argsort(-gg[p])[:26]]
            c, k = _alike(yy[ix], p, lag, around)
            free = np.ones(p.size, bool)
            for _ in range(4):
                mem = _largest_group(c >= .45, free)
                if mem is None or mem[1].size < 4:
                    break
                cut = np.stack([yy[:, v - _PRE:v + _POST + 1] for v in p[mem[1]] + lag[k[mem[0], mem[1]]]])
                cut = cut - cut.mean(2, keepdims=True)
                shape = np.median(cut, 0) if len(cut) > 5 else cut.mean(0)
                size = np.ptp(shape, axis=1)
                mask = size >= .45 * size[ix].max()
                if mask.sum() >= 2:
                    shapes.append(shape)
                    masks.append(mask)
                free[mem[1]] = False
        if not shapes:
            continue
        match = _match(yy, np.stack(shapes), np.stack(masks), nf)
        for shape_mask, r in zip(masks, match):
            c = _best_chain(r)
            if c is not None:
                out.append(_describe(yy, r, shape_mask, *c, s, background))
    return out


def _match(yy, shapes, masks, nf):
    """Likeness (-1..1) of every place of the window to every shape on its own channels."""
    w, t = yy.shape[1], shapes * masks[:, :, None]
    num = np.fft.irfft((np.fft.rfft(yy, nf)[None] * np.conj(np.fft.rfft(t, nf))).sum(1), nf)[:, :w - _LEN + 1]
    m = np.cumsum(np.pad(yy, ((0, 0), (1, 0))), axis=1)
    m = (m[:, _LEN:] - m[:, :-_LEN]) / _LEN
    e = np.cumsum(np.pad(yy ** 2, ((0, 0), (1, 0))), axis=1)
    e = e[:, _LEN:] - e[:, :-_LEN] - _LEN * m ** 2
    return num / np.sqrt((masks.astype(float) @ e) * (t ** 2).sum((1, 2))[:, None] + 1e-6)


def _best_chain(r):
    p, _ = find_peaks(r, height=.45, distance=int(.25 * FS))
    if p.size < 5:
        return None
    t, v = p / FS, r[p]
    d = t[None] - t[:, None]
    links = [((d > q * .67) & (d < q * 1.33)).any(1).sum() for q in _PERIODS]
    best = None
    for j in np.argsort(links)[::-1][:6]:
        if links[j] * _PERIODS[j] < 7.5:
            continue
        score, path, missing = _chain(t, v, _PERIODS[j])
        u = t[path]
        if len(path) < 5 or u[-1] - u[0] + np.median(np.diff(u)) < MIN_DURATION_S:
            continue
        if best is None or score > best[0]:
            best = (score, path, missing)
    return None if best is None else (p, v, *best)


def _describe(yy, r, mask, p, v, score, path, missing, start, background):
    q = p[path]
    t = q / FS
    d = np.diff(t)
    period = float(np.median(d))
    even = np.where(d > 1.5 * period, d / 2, d)
    seg = np.stack([yy[:, k:k + _LEN] for k in q])
    seg = seg - seg.mean(2, keepdims=True)
    m = seg.mean(0)
    wd, ch = width_ms(m)
    passed = np.setdiff1d(np.where((p > q[0]) & (p < q[-1]))[0], path)
    strong = (v[passed] >= np.median(v[path]) - .05).sum() if passed.size else 0
    power, peak = (yy[mask] ** 2).mean(0), np.abs(yy[mask]).max(0)
    size = np.array([(s[mask] * m[mask]).sum() for s in seg]) / ((m[mask] ** 2).sum() + 1e-9)
    top = np.median([peak[k:k + _LEN].max() for k in q])
    between, opposite, energy, big = [], [], [], []
    for a, b in zip(q[:-1], q[1:]):
        h = max(int(.3 * (b - a)), 10)
        if b - h > a + h:
            between.append(r[a + h:b - h + 1].max())
            opposite.append(r[a + 5:b - 4].min())
        lo, hi = a + _LEN - 4, b + 4
        if hi - lo > 2:
            big.append(peak[lo:hi].max() / (top + 1e-6))
        if hi - lo > 4:
            energy.append(power[lo:hi].mean())
    own = np.mean([power[k + 4:k + _LEN - 8].mean() for k in q])
    amp = np.ptp(m, axis=1)
    spec = np.abs(np.fft.rfft(m[ch] * np.hanning(_LEN), 256)) ** 2
    fr = np.fft.rfftfreq(256, 1 / FS)
    j = int(np.argmax(np.abs(m[ch] - np.median(m[ch]))))
    f = (m - np.median(m, axis=1, keepdims=True))[:, max(0, j - 1):j + 2].mean(1)              # field at the peak
    span = yy[:, q[0]:q[-1] + _LEN]
    log = lambda a: float(np.log(max(a, 1e-3)))                                                # noqa: E731
    match_ = float(np.mean(v[path]))
    mid = float(np.median(between)) if between else 1.
    x = (log(len(q)), float(np.std(even) / np.mean(even)), missing / len(q), score / len(q), log(score), passed.size / len(q),
         strong / len(q), match_, float(np.percentile(v[path], 20)), mid, match_ - mid,
         log(np.sqrt(own / (np.mean(energy) + 1e-6)) if energy else 1.),
         log((m[mask] ** 2).mean() / ((seg[:, mask] - m[mask]) ** 2).mean()), log(wd), log((amp / background).max()), log(amp.max()),
         float(spec[(fr >= 7.5) & (fr <= 13)].sum() / spec[(fr >= 2) & (fr <= 30)].sum()),
         max(0., log(max(amp[0], amp[1]) / (max(amp[3], amp[4], amp[5]) + 1e-6))), mask.sum() / 19, log(1 / period),
         float(np.median(opposite)) if opposite else -1., float(np.std(size) / (np.mean(size) + 1e-6)),
         float(np.median(big)) if big else 1.,
         float((f[_ADJ[ch] > 0] * np.sign(f[ch])).max() / (abs(f[ch]) + 1e-6)), float(np.corrcoef(f, _ADJ @ f / _ADJ.sum(1))[0, 1]),
         log(np.median(np.median(np.abs(span), axis=1) / .6745 / background)),
         log((np.percentile(np.abs(span), 98, axis=1) / background).max()))
    return {"t0": float((start + q[0] + _PRE) / FS), "t1": float((start + q[-1] + _PRE) / FS), "n": len(q), "hz": 1 / period,
            "cv": x[1], "width_ms": wd, "amplitude": float(amp.max()), "channel": ch, "field": np.round(f / (abs(f[ch]) + 1e-9), 3).tolist(),
            "x": [float(a) for a in x]}


# -- from a recording to events --------------------------------------------
def prepare(sig) -> np.ndarray | None:
    """19 scalp channels at 128 Hz, or None when one is absent. With electrodes beyond these and the ears the average is taken
    again over the 19: unused inputs of the amplifier all carry one and the same signal, and the common average spreads it over the
    head (Siena PN10, increment 157)."""
    up = [c.upper() for c in sig.channel_names]
    if any(c not in up for c in CHANNELS):
        return None
    ratio = Fraction(int(FS), int(round(sig.sampling_rate_hz)))
    x = sig.signal[[up.index(c) for c in CHANNELS]].astype(np.float64)
    if any(is_eeg_channel(c) and c.upper() not in (*CHANNELS, "A1", "A2", "M1", "M2") for c in sig.channel_names):
        x = x - x.mean(0)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=1)


PULSE_RATE_TOLERANCE = .12


def find_chains(x: np.ndarray, heart_band: tuple[float, float], qrs_times_s=None, pulse: bool = False, first: int = 0) -> list[dict]:
    """The chains after the subtraction of the heartbeat. ``pulse``: when the beat was found in the EEG itself (no readable ECG channel),
    also the chains at the rate of that beat before the subtraction, with ``pulse`` True: heart or discharges, nobody checked
    (increment 160). ``first``: see ``chains``."""
    beats, own = None, False
    if qrs_times_s is not None and len(qrs_times_s) >= 20:
        beats = np.round(np.asarray(qrs_times_s) * FS).astype(int)
        if _steady_seconds(beats, *heart_band) < .5 * x.shape[1] / FS:
            beats = None                                    # the ECG channel itself is unreadable
    if beats is None:
        beats = find_heartbeat(x, heart_band)
        own = beats is not None
    out = [c for c in chains(x if beats is None else subtract_heartbeat(x, beats), first) if c["hz"] <= MAX_HZ]
    if pulse and own:
        rate = FS / float(np.median(np.diff(beats)))
        out += [{**c, "pulse": True} for c in chains(x, first) if c["hz"] <= MAX_HZ and abs(c["hz"] / rate - 1) <= PULSE_RATE_TOLERANCE]
    return out


PIECE_S, COMMON_S = 1200.0, 60.0


def pieces(duration_s: float) -> list[tuple[float, float]]:
    """A long recording in pieces of 20 min (about the length the detector was trained on) with 1 min in common; a remainder
    shorter than a third of a piece joins the last one."""
    out, t = [], 0.0
    while duration_s - (t + PIECE_S) >= PIECE_S / 3:
        out.append((t, t + PIECE_S))
        t += PIECE_S - COMMON_S
    return out + [(t, duration_s)]


def eye_movement(field, opposite: float = .5) -> bool:
    """Horizontal eye movements: the largest deflection at F7 or F8, the other one of opposite sign and at least half as large.
    Rare in routine EEG with the eyes closed; steady for minutes when a patient under monitoring reads or looks around."""
    f = np.asarray(field, float)
    k, a, b = int(np.argmax(np.abs(f))), CHANNELS.index("F7"), CHANNELS.index("F8")
    return k in (a, b) and f[b if k == a else a] / f[k] <= -opposite


def piece_chains(x: np.ndarray, heart_band: tuple[float, float], qrs_times_s=None, pulse: bool = False, first: int = 0) -> list[dict]:
    """One piece of a long-term recording."""
    return [c for c in find_chains(x, heart_band, qrs_times_s, pulse, first) if not eye_movement(c["field"])]


def find_chains_long(x: np.ndarray, heart_band: tuple[float, float], qrs_times_s=None, pulse: bool = False) -> list[dict]:
    """``piece_chains`` piece by piece: the pulse, the background and the sleep stage change over the hours (increment 157)."""
    out, qrs = [], None if qrs_times_s is None else np.asarray(qrs_times_s, float)
    for a, b in pieces(x.shape[1] / FS):
        beats = None if qrs is None else qrs[(qrs >= a) & (qrs < b)] - a
        for c in piece_chains(x[:, int(a * FS):int(b * FS)], heart_band, beats, pulse):
            out.append({**c, "t0": c["t0"] + a, "t1": c["t1"] + a})
    return out


def heart_band(age_years: float | None) -> tuple[float, float]:
    """Pulse, beats per second; a little wider than the resting range, because the recordings differ."""
    for below, lo, hi in ((1, 1.3, 3.2), (3, 1.2, 2.9), (8, 1.0, 2.4), (12, .9, 2.2)):
        if age_years is not None and age_years < below:
            return lo, hi
    return .75, 2.0


def focus(field) -> np.ndarray:
    """The field at the peak with the focus positive (1 on its strongest channel). On the average reference a wide field has a
    second pole on the other side; when both are strong the focus is the negative one, as in most epileptiform discharges."""
    f = np.asarray(field, float)
    up, down = f.max(), -f.min()
    f = -f if (down > up if min(up, down) < TWO_POLES * max(up, down) else True) else f
    return f / max(f.max(), 1e-9)


def side_of(field) -> str:
    """'left' | 'right' | 'generalized' from the oriented field (see ``focus``)."""
    f = np.maximum(np.asarray(field, float), 0)
    left, right = f[_LEFT].sum(), f[_RIGHT].sum()
    if min(left, right) >= SYMMETRIC * max(left, right):
        return "generalized"
    return "left" if left > right else "right"


SYMMETRIC, TWO_POLES, JOIN_S = .6, .8, 10.0


def merge_chains(found: list[dict]) -> list[dict]:
    """Chains (with ``score``) less than 10 s apart -> one pattern: its span, rate, side and field. Two foci on different sides
    with their own rates for at least 10 s are bilateral independent (ACNS 2021)."""
    groups: list[list[dict]] = []
    for c in sorted(found, key=lambda c: c["t0"]):
        if groups and c["t0"] - max(q["t1"] for q in groups[-1]) <= JOIN_S:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        w = np.array([c["n"] * np.exp(min(c["score"], 8.)) for c in g])
        order = np.argsort([c["hz"] for c in g])
        k = order[np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]
        field = np.average([focus(c["field"]) for c in g], axis=0, weights=w)
        best, side = max(g, key=lambda c: c["score"]), side_of(field)
        sides = {s: [c for c in g if side_of(focus(c["field"])) == s] for s in ("left", "right")}
        if any(min(a["t1"], b["t1"]) - max(a["t0"], b["t0"]) >= MIN_DURATION_S - 1 and max(a["hz"], b["hz"]) > 1.25 * min(a["hz"], b["hz"])
               for a in sides["left"] for b in sides["right"]):
            side = "bilateral_independent"
        out.append({"t0": min(c["t0"] for c in g), "t1": max(c["t1"] for c in g), "hz": float(g[k]["hz"]), "side": side, "field": field,
                    "score": best["score"], "cv": best["cv"], "n": best["n"], "width_ms": best["width_ms"], "amplitude": best["amplitude"],
                    "channel": int(np.argmax(field)), "longest_s": max(c["t1"] - c["t0"] + 1 / c["hz"] for c in g)})
    return out


def detect(sig, model, thr, qrs_times_s=None, duration_s: float | None = None, long: bool = False) -> list[Event] | None:
    """Events on the average-reference signal; ``None`` when the 19 scalp channels are not all there. Events between the two
    thresholds carry ``periodic_doubt`` = "unsure"; waves subtracted as the pulse without an ECG channel, though they score as high as
    discharges, "no_ecg" (increment 160). ``long``: piece by piece, for long-term recordings."""
    x = prepare(sig)
    if x is None:
        return None
    found = (find_chains_long if long else find_chains)(x, heart_band(sig.patient.age_years), qrs_times_s, pulse=thr.periodic_pulse_warning)
    return events(score(found, model), model, duration_s or x.shape[1] / FS, thr)


def score(found: list[dict], model) -> list[dict]:
    if found:
        for c, s in zip(found, model.decision(np.array([c["x"] for c in found]))):
            c["score"] = float(s)
    return found


def events(found: list[dict], model, duration: float, thr) -> list[Event]:
    """Scored chains -> the marks: sure, "unsure" and "no_ecg" (see ``detect``)."""
    review, critical = model.meta["review_threshold"], model.meta["critical_threshold"]
    marks = merge_chains([c for c in found if c["score"] >= review and not c.get("pulse")])
    red = [p for p in marks if p["score"] >= critical]
    doubt = [p for p in merge_chains([c for c in found if c["score"] >= critical and c.get("pulse")])
             if not any(min(p["t1"], m["t1"]) - max(p["t0"], m["t0"]) > 6 for m in red)]
    return [_event(p, review, critical, duration, thr) for p in marks] + [_event(p, review, critical, duration, thr, "no_ecg") for p in doubt]


def _event(p: dict, review: float, critical: float, duration: float, thr, doubt: str | None = None) -> Event:
    from .periodic import _prevalence

    code = {"generalized": "gpds", "bilateral_independent": "bipds"}.get(p["side"], "lpds")
    region = {"gpds": "generalized", "bipds": "bilateral"}.get(code, "hemispheric")
    names = [_NAMES[c] for c in CHANNELS]
    chans = sorted(n for n, f in zip(names, p["field"]) if f >= .45) or [names[p["channel"]]]
    doubt = doubt or (None if p["score"] >= critical else "unsure")
    sure = doubt is None
    # a place on the scale of the score, not a probability: 0.4 at the review threshold, 0.5 at the critical one
    conf = min(.9, .5 + .1 * (p["score"] - critical)) if sure else .4 if doubt == "no_ecg" else .4 + .1 * (p["score"] - review) / (critical - review)
    hz = round(p["hz"], 1)
    iic = bool(thr.iic_freq_hz_min <= p["hz"] <= thr.iic_freq_hz_max)
    prevalence = _prevalence((p["t1"] - p["t0"]) / max(duration, 1e-9))
    return Event(
        code=code, label_ru=LABELS[code][0], label_uz=LABELS[code][1], group="periodic",
        localization=Localization(channels=chans, region=region, lateralization=p["side"]),
        t_start=round(p["t0"], 1), t_end=round(p["t1"], 1), confidence=round(float(conf), 3),
        acns=AcnsModifiers(frequency_hz=hz, prevalence=prevalence, plus_features=[], iic=iic),
        evidence=[EventEvidence(feature="pd_frequency_hz", value=hz, unit="Hz"),
                  EventEvidence(feature="pd_isi_cv", value=round(p["cv"], 3)),
                  EventEvidence(feature="pd_shape_score", value=round(p["score"], 2), reference=f"{review}..{critical}" if doubt == "unsure" else f">= {critical}"),
                  EventEvidence(feature="pd_dominant_channel_amp_uv", value=round(p["amplitude"], 1), unit="uV", channels=[names[p["channel"]]])],
        metadata={"prevalence": prevalence, "iic": iic, "dominant_channel": names[p["channel"]], "longest_run_s": round(p["longest_s"], 1),
                  "discharge_width_ms": round(p["width_ms"]), "detector": "repeating_shape", **({} if sure else {"periodic_doubt": doubt})})
