"""Raw-signal segments and spectrograms for the regional page (increment 107, visualisation phase 1).

Both are *measured* views of the recording (no inference): decimated, band-passed traces of the standard 10-20 electrodes in
the neighbourhood of the cursor (embedded within a byte budget), and time-frequency maps of log10 absolute power per cell
(lobe x hemisphere, common-average reference).  Scalp view only; not source localisation.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from ..layer3_features.regional import REGIONS, canonical, usable_channels

RAW_FS = 64.0                       # embedded trace sampling rate (low-pass 30 Hz)
RAW_BAND = (0.5, 30.0)
DISPLAY_ORDER = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
SPEC_FMIN, SPEC_FMAX, SPEC_DF = 1.0, 30.0, 0.5
SPEC_WIN_S, SPEC_MAX_COLS = 4.0, 720


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _decimate(x: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(4, [RAW_BAND[0], min(RAW_BAND[1], 0.45 * fs)], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, np.nan_to_num(x, nan=0.0), axis=-1)
    up, down = int(RAW_FS), int(round(fs))
    g = np.gcd(up, down)
    return resample_poly(y, up // g, down // g, axis=-1)


def _segments_plan(duration_s: float, events: Sequence[Mapping], per_s_bytes: float, budget: int, seg_s: float = 30.0) -> list[tuple[float, float]]:
    """Whole record if it fits the budget; otherwise segments around events (by confidence) plus evenly spaced coverage."""
    if duration_s * per_s_bytes <= budget:
        return [(0.0, duration_s)]
    n_total = max(1, int(budget // (seg_s * per_s_bytes)))
    segs: list[tuple[float, float]] = []
    ev = sorted((e for e in events if e.get("t0") is not None), key=lambda e: -float(e.get("conf", 0)))
    for e in ev[: n_total // 2]:
        a = max(0.0, min(duration_s - seg_s, float(e["t0"]) - seg_s / 2))
        segs.append((a, a + seg_s))
    rest = n_total - len(segs)
    if rest > 0:
        for k in range(rest):
            a = (k + 0.5) / rest * duration_s - seg_s / 2
            a = max(0.0, min(duration_s - seg_s, a))
            segs.append((a, a + seg_s))
    segs.sort()
    merged: list[list[float]] = []
    for a, b in segs:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def raw_segments(signal: np.ndarray, channels: Sequence[str], fs: float, events: Sequence[Mapping] = (), budget_bytes: int = 2_000_000) -> dict | None:
    """Decimated int16 traces of the standard electrodes (recorded reference) for the segments that fit ``budget_bytes``."""
    idx = usable_channels(signal, channels)
    if len(idx) < 3:
        return None
    names = [canonical(channels[i]) for i in idx]
    order = [n for n in DISPLAY_ORDER if n in names] + [n for n in names if n not in DISPLAY_ORDER]
    rows = [idx[names.index(n)] for n in order]
    per_s = len(order) * RAW_FS * 2.0 * 4.0 / 3.0                       # int16 bytes -> base64 bytes
    fs = float(fs)
    dur = float(signal.shape[1] / fs)
    plan = _segments_plan(dur, events, per_s, budget_bytes)
    segs = []
    margin = 2.0
    for a, b in plan:
        i0, i1 = int(max(0.0, a - margin) * fs), int(min(dur, b + margin) * fs)
        x = np.asarray(signal[rows, i0:i1], float)
        d = _decimate(x, fs)
        k0 = int(round((a - max(0.0, a - margin)) * RAW_FS)); k1 = k0 + int(round((b - a) * RAW_FS))
        d = d[:, k0:k1]
        scale = np.maximum(np.percentile(np.abs(d), 99.5, axis=1), 1.0) / 30000.0          # per-channel int16 scale (uV per count)
        q = np.clip(np.round(d / scale[:, None]), -32000, 32000).astype("<i2")
        segs.append({"t0": round(a, 3), "n": int(q.shape[1]), "scale": [round(float(s), 5) for s in scale], "data": _b64(q)})
    return {"fs": RAW_FS, "channels": order, "segments": segs, "band": list(RAW_BAND), "whole_record": bool(len(plan) == 1 and plan[0][0] == 0.0 and abs(plan[0][1] - dur) < 1e-6),
            "bytes": int(sum(len(s["data"]) for s in segs))}


def spectrogram_cells(signal: np.ndarray, channels: Sequence[str], fs: float) -> dict | None:
    """log10 absolute power (1-30 Hz, 0.5 Hz bins) per cell (lobe x hemisphere), common-average reference, uint8-quantised."""
    idx = usable_channels(signal, channels)
    if len(idx) < 8:
        return None
    names = [canonical(channels[i]) for i in idx]
    fs = float(fs)
    dur = float(signal.shape[1] / fs)
    ncol = int(min(SPEC_MAX_COLS, max(8, np.floor(dur / 2.0))))
    nwin = int(SPEC_WIN_S * fs)
    if signal.shape[1] < nwin:
        return None
    f = np.fft.rfftfreq(nwin, 1.0 / fs)
    band = (f >= SPEC_FMIN) & (f <= SPEC_FMAX)
    fb = f[band]
    # interpolate onto a regular 0.5 Hz grid (nwin may give a different native resolution)
    grid = np.arange(SPEC_FMIN, SPEC_FMAX + 1e-9, SPEC_DF)
    hann = np.hanning(nwin)
    cells = {}
    for lobe, chans in REGIONS.items():
        for side, odd in (("L", 1), ("R", 0)):
            ci = [names.index(c) for c in chans if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if ci:
                cells[(lobe, side)] = ci
    P = np.zeros((len(names), ncol, len(grid)))
    for c in range(ncol):
        tc = (c + 0.5) * dur / ncol
        a = int(max(0, min(signal.shape[1] - nwin, tc * fs - nwin / 2)))
        x = np.asarray(signal[idx, a:a + nwin], float)
        x = np.nan_to_num(x, nan=0.0)
        x = x - x.mean(axis=0, keepdims=True)                     # common-average reference over the standard electrodes
        x = (x - x.mean(axis=1, keepdims=True)) * hann
        p = np.abs(np.fft.rfft(x, axis=1)[:, band]) ** 2 * (2.0 / (fs * np.sum(hann ** 2)))
        for ch in range(len(names)):
            P[ch, c] = np.interp(grid, fb, p[ch])
    out, keys = [], []
    for k, ci in cells.items():
        out.append(np.log10(P[ci].mean(axis=0) + 1e-12))
        keys.append(f"{k[0]}_{k[1]}")
    L = np.array(out)                                              # cell x time x freq
    lo, hi = float(np.percentile(L, 2)), float(np.percentile(L, 98))
    q = np.clip(np.round((L - lo) / max(hi - lo, 1e-6) * 255), 0, 255).astype("uint8")
    return {"cells": keys, "ncol": int(ncol), "nf": int(len(grid)), "f0": SPEC_FMIN, "df": SPEC_DF, "lo": round(lo, 3), "hi": round(hi, 3), "data": _b64(q), "duration_s": round(dur, 2),
            "bytes": int(q.size * 4 / 3)}
