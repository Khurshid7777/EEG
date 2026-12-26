"""Evoked responses: the peaks of an averaged curve and whether they can be trusted (increment 164). Research code, not used by the pages.

Arm: the median nerve is stimulated at the wrist; N9 is read over the shoulder (Erb's point), N13 over the neck, N20 over the opposite side of the
scalp. Eye: a pattern reverses; P100 is read over the back of the head. A peak is trusted only when both halves of the stimuli show it.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def clean(average: np.ndarray, fs: float, low: float | None, high: float) -> np.ndarray:
    sos = butter(2, high, fs=fs, output="sos") if low is None else butter(2, [low, high], "band", fs=fs, output="sos")
    return sosfiltfilt(sos, average, axis=-1)


def peak(x: np.ndarray, t_ms: np.ndarray, lo: float, hi: float, sign: int = -1, around: float = 12) -> tuple[float, float] | None:
    """The largest real peak (not the edge of the window) of the given sign -> (time, height over the lowest points `around` ms on both sides)."""
    y = sign * x
    k = np.flatnonzero((t_ms[1:-1] >= lo) & (t_ms[1:-1] <= hi) & (y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:])) + 1
    if not len(k):
        return None
    i = k[np.argmax(y[k])]
    a, b = np.searchsorted(t_ms, [t_ms[i] - around, t_ms[i] + around])
    return float(t_ms[i]), float(y[i] - max(y[max(a, 0):i + 1].min(), y[i:b].min()))


def twice(avg: np.ndarray, halves: np.ndarray, t_ms: np.ndarray, lo: float, hi: float, sign: int = -1, apart_ms: float = 1.0, times_noise: float = 5.0,
          around: float = 12) -> dict:
    """Peak of the average, trusted when both halves show it at the same moment and it stands out of the noise (half the difference of the halves)."""
    p, q = peak(avg, t_ms, lo, hi, sign, around), [peak(h, t_ms, lo, hi, sign, around) for h in halves]
    w = (t_ms >= lo - 5) & (t_ms <= hi + 5)
    d = (halves[0] - halves[1])[w]
    noise = float(np.std(d - np.polyval(np.polyfit(t_ms[w], d, 1), t_ms[w])) / 2)
    ok = p is not None and all(v is not None and abs(v[0] - p[0]) <= apart_ms for v in q) and p[1] >= times_noise * noise
    return {"ms": None if p is None else round(p[0], 2), "size": None if p is None else round(p[1], 3), "noise": round(noise, 3), "trusted": bool(ok)}
