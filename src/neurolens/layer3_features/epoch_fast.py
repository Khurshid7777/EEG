"""The epoch features of the monitor for many epochs at once (increment 191): the same numbers as ``compute_features``, plus the
regularity of the waves of every channel, without the per-channel summaries that a detector does not need."""
from __future__ import annotations

import numpy as np

from .rhythm_ac import FS_LOW, LAG_MAX_S, LAG_MIN_S, WIN_S
from .spectral import BANDS


def epoch_arrays(data: np.ndarray, fs: float, rhythm: bool = True) -> dict:
    """``data`` [channels, samples], filtered and re-referenced; 2-s epochs every second. Arrays are [epochs, channels]."""
    x = np.asarray(data, float)
    win, hop = int(round(2 * fs)), int(round(fs))
    n = max(0, (x.shape[1] - win) // hop + 1)
    if n == 0:
        z = np.zeros((0, x.shape[0]))
        return {"epoch_rms": z, "epoch_domfreq": z, "epoch_band_conc": z, "epoch_relpow": {b: z for b in BANDS}, "epoch_rho": z}
    seg = np.lib.stride_tricks.sliding_window_view(x, win, axis=1)[:, ::hop][:, :n]                     # channels, epochs, samples
    w = np.hanning(win)
    f = np.fft.rfftfreq(win, 1 / fs)
    psd = np.abs(np.fft.rfft((seg - seg.mean(-1, keepdims=True)) * w, axis=-1)) ** 2 / (np.sum(w**2) + 1e-12)
    total = np.trapezoid(psd, f, axis=-1) + 1e-12
    rel = {}
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        rel[b] = (np.trapezoid(psd[..., m], f[m], axis=-1) / total).T if m.any() else np.zeros((n, x.shape[0]))
    m = (f >= 1.0) & (f <= 30.0)
    fm, p = f[m], psd[..., m]
    dom = fm[np.argmax(p, axis=-1)]
    near = (fm >= dom[..., None] - 1.0) & (fm <= dom[..., None] + 1.0)
    return {"epoch_rms": np.sqrt(np.mean(seg**2, axis=-1)).T, "epoch_domfreq": dom.T, "epoch_band_conc": ((p * near).sum(-1) / (p.sum(-1) + 1e-12)).T,
            "epoch_relpow": rel, **({"epoch_rho": channel_rhythm(x, fs, n)} if rhythm else {})}


def channel_rhythm(x: np.ndarray, fs: float, n: int) -> np.ndarray:
    """As ``rhythm_ac.epoch_rhythm`` (highest autocorrelation of 0.5-8 Hz over the last 8 s), for every channel. NaN without 8 s of history."""
    from scipy.signal import butter, resample_poly, sosfiltfilt

    out = np.full((n, x.shape[0]), np.nan)
    if x.shape[1] < int(WIN_S * fs):
        return out
    y = sosfiltfilt(butter(4, [0.5, 8.0], "band", fs=fs, output="sos"), x, axis=1)
    g = np.gcd(int(FS_LOW), int(round(fs)))
    y = resample_poly(y, int(FS_LOW) // g, int(round(fs)) // g, axis=1)
    w, lo, hi = int(WIN_S * FS_LOW), int(LAG_MIN_S * FS_LOW), int(LAG_MAX_S * FS_LOW)
    ends = np.array([int(round((k + 2) * FS_LOW)) for k in range(n)])
    ok = np.flatnonzero((ends >= w) & (ends <= y.shape[1]))
    for part in np.array_split(ok, max(1, len(ok) // 256)):
        if len(part) == 0:
            continue
        s = np.stack([y[:, ends[k] - w:ends[k]] for k in part])
        s = s - s.mean(-1, keepdims=True)
        q = np.fft.rfft(s, 2 * w, axis=-1)
        ac = np.fft.irfft(q * np.conj(q), 2 * w, axis=-1)[..., :hi + 1]
        out[part] = (ac / np.maximum(ac[..., :1], 1e-12))[..., lo:hi + 1].max(-1)
    return out
