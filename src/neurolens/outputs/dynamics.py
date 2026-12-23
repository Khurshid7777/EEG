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

from ..layer3_features.regional import MAX_PTP_UV, REGIONS, canonical, usable_channels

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


def _segments_plan(duration_s: float, events: Sequence[Mapping], per_s_bytes: float, budget: int, seg_s: float = 30.0,
                   must: Sequence[float] = ()) -> list[tuple[float, float]]:
    """Whole record if it fits the budget; otherwise segments around events (by confidence) plus evenly spaced coverage."""
    if duration_s * per_s_bytes <= budget:
        return [(0.0, duration_s)]
    n_total = max(1, int(budget // (seg_s * per_s_bytes)))
    segs: list[tuple[float, float]] = []
    for t in list(must)[:max(1, n_total // 2)]:                                      # moments another view links to
        a = max(0.0, min(duration_s - seg_s, float(t) - seg_s / 2))
        segs.append((a, a + seg_s))
    ev = sorted((e for e in events if e.get("t0") is not None), key=lambda e: -float(e.get("conf", 0)))
    for e in ev[: max(0, min(n_total // 2, n_total - len(segs)))]:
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


def raw_segments(signal: np.ndarray, channels: Sequence[str], fs: float, events: Sequence[Mapping] = (), budget_bytes: int = 2_000_000,
                 must: Sequence[float] = ()) -> dict | None:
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
    plan = _segments_plan(dur, events, per_s, budget_bytes, must=must)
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
    good = np.ones((len(names), ncol), bool)
    lobes_lr = [lb for lb in REGIONS if (lb, "L") in cells and (lb, "R") in cells]
    in_lobe = {lb: {i for i in cells[(lb, "L")] + cells[(lb, "R")]} for lb in lobes_lr}
    LR = {lb: np.full((2, ncol, len(grid)), np.nan) for lb in lobes_lr}      # increment 139: left/right power, leave-lobe-out reference
    scl = 2.0 / (fs * np.sum(hann ** 2))
    for c in range(ncol):
        tc = (c + 0.5) * dur / ncol
        a = int(max(0, min(signal.shape[1] - nwin, tc * fs - nwin / 2)))
        x = np.asarray(signal[idx, a:a + nwin], float)
        x = np.nan_to_num(x, nan=0.0)
        good[:, c] = np.ptp(x, axis=1) <= MAX_PTP_UV                # increment 139: good channels for the symmetry index
        xc = x - x.mean(axis=0, keepdims=True)                    # common-average reference over the standard electrodes
        xc = (xc - xc.mean(axis=1, keepdims=True)) * hann
        p = np.abs(np.fft.rfft(xc, axis=1)[:, band]) ** 2 * scl
        for ch in range(len(names)):
            P[ch, c] = np.interp(grid, fb, p[ch])
        if lobes_lr:
            F = np.fft.rfft((x - x.mean(axis=1, keepdims=True)) * hann, axis=1)[:, band]       # un-referenced spectra (linear)
            gi = np.flatnonzero(good[:, c])
            for lb in lobes_lr:
                ref = [i for i in gi if i not in in_lobe[lb]]
                if len(ref) < 4:
                    continue
                Fr = F - F[ref].mean(axis=0, keepdims=True)                 # leave-lobe-out average reference: the lobe's own activity does not leak into it
                pw = np.abs(Fr) ** 2 * scl
                for k, sd in enumerate(("L", "R")):
                    ci = [i for i in cells[(lb, sd)] if good[i, c]]
                    if ci:
                        LR[lb][k, c] = np.interp(grid, fb, pw[ci].mean(axis=0))
    out, keys = [], []
    for k, ci in cells.items():
        out.append(np.log10(P[ci].mean(axis=0) + 1e-12))
        keys.append(f"{k[0]}_{k[1]}")
    L = np.array(out)                                              # cell x time x freq
    lo, hi = float(np.percentile(L, 2)), float(np.percentile(L, 98))
    q = np.clip(np.round((L - lo) / max(hi - lo, 1e-6) * 255), 0, 255).astype("uint8")
    out_d = {"cells": keys, "ncol": int(ncol), "nf": int(len(grid)), "f0": SPEC_FMIN, "df": SPEC_DF, "lo": round(lo, 3), "hi": round(hi, 3), "data": _b64(q), "duration_s": round(dur, 2),
             "bytes": int(q.size * 4 / 3)}
    out_d["asym"] = symmetry_index(LR, grid, good, names, step_s=dur / ncol)
    if out_d["asym"]:
        out_d["asym"].update(asymmetry_map(LR, grid, out_d["asym"]["lobes"], step_s=dur / ncol))
    return out_d


ASYM_SMOOTH_S = 30.0
ASYM_RANGE = 0.6   # log10 units mapped to +-127 (saturates beyond: x4 in power)


def asymmetry_map(LR: Mapping, grid: np.ndarray, lobes: Sequence[str], step_s: float = 2.0) -> dict:
    """log10(L) - log10(R) per lobe pair, column and integer frequency (1-30 Hz), int8 in units of ``ASYM_RANGE``/127 (-128 = missing).

    From unquantised power with a leave-lobe-out average reference (the display spectrogram is clipped at its 98th percentile, which
    would erase differences exactly at spectral peaks; the full common average lets a strong focal rhythm leak into the reference)."""
    w = max(1, int(round(ASYM_SMOOTH_S / max(step_s, 1e-6))))
    LR = {lb: _nan_moving_mean(LR[lb], w) for lb in LR}              # Amendment A1: ~30 s averaging (single 4 s spectra are speckle)
    fsel = np.isclose(grid % 1.0, 0.0)
    ncol = next(iter(LR.values())).shape[1]
    q = np.full((len(lobes), ncol, int(fsel.sum())), -128, dtype=np.int8)
    for k, lb in enumerate(lobes):
        pl, pr = LR[lb][0][:, fsel], LR[lb][1][:, fsel]
        ok = np.isfinite(pl).all(axis=1) & np.isfinite(pr).all(axis=1)
        d = np.log10(pl[ok] + 1e-12) - np.log10(pr[ok] + 1e-12)
        q[k, ok] = np.clip(np.round(d / ASYM_RANGE * 127), -127, 127).astype(np.int8)
    return {"map": _b64(q), "map_nf": int(q.shape[2]), "map_f0": float(grid[fsel][0]), "map_df": 1.0, "map_range": ASYM_RANGE}


BSI_FMAX = 25.0
BSI_SMOOTH_S = 60.0   # Amendment A1 (increment 139): power is averaged over ~60 s before the index; single 4 s spectra give a noise floor of BSI ~0.44


def _nan_moving_mean(a: np.ndarray, w: int) -> np.ndarray:
    """NaN-aware centred moving mean over the column axis (axis 1) of (2, column, frequency)."""
    if w <= 1:
        return a
    ok = np.isfinite(a)
    z = np.where(ok, a, 0.0)
    cs = np.concatenate([np.zeros_like(z[:, :1]), np.cumsum(z, axis=1)], axis=1)
    cn = np.concatenate([np.zeros_like(z[:, :1]), np.cumsum(ok, axis=1)], axis=1)
    n = a.shape[1]
    lo = np.clip(np.arange(n) - w // 2, 0, n)
    hi = np.clip(np.arange(n) + w // 2 + 1, 0, n)
    cnt = cn[:, hi] - cn[:, lo]
    return np.where(cnt > 0, (cs[:, hi] - cs[:, lo]) / np.maximum(cnt, 1), np.nan)


def symmetry_index(LR: Mapping, grid: np.ndarray, good: np.ndarray, names: Sequence[str], step_s: float = 2.0) -> dict | None:
    """Signed symmetry index (R-L)/(R+L) per lobe and column, and the brain symmetry index (increment 139; descriptive).

    ``LR[lobe]`` holds mean linear power of the good channels of each side (2 x column x frequency; NaN where a side has no good channel;
    leave-lobe-out average reference).  Signed index averaged over 1-25 Hz (positive: right stronger).  BSI = mean over lobes of the mean
    absolute index.  A column with fewer good channels than ``min(MIN_GOOD_CHANNELS, n)`` gives ``None``.  No normative limits."""
    from ..layer3_features.regional import MIN_GOOD_CHANNELS

    lobes = list(LR)
    if not lobes:
        return None
    fsel = grid <= BSI_FMAX
    ncol = good.shape[1]
    need = min(MIN_GOOD_CHANNELS, len(names))
    w = max(1, int(round(BSI_SMOOTH_S / max(step_s, 1e-6))))
    LR = {lb: _nan_moving_mean(LR[lb], w) for lb in LR}              # long-window spectral averaging (as in the BSI literature)
    si = {lb: [] for lb in lobes}
    bsi = []
    for c in range(ncol):
        col_ok = int(good[:, c].sum()) >= need
        vals = []
        for lb in lobes:
            v = None
            pl, pr = LR[lb][0][c][fsel], LR[lb][1][c][fsel]
            if col_ok and np.isfinite(pl).all() and np.isfinite(pr).all():
                ind = (pr - pl) / (pr + pl + 1e-12)
                v = (float(ind.mean()), float(np.abs(ind).mean()))
            si[lb].append(None if v is None else round(v[0], 2))
            if v is not None:
                vals.append(v[1])
        bsi.append(round(float(np.mean(vals)), 2) if vals else None)
    return {"lobes": lobes, "fmax": BSI_FMAX, "si": si, "bsi": bsi,
            "note": "descriptive; positive = right stronger; no normative limits; electrode artefact causes asymmetry"}


AMP_BAND = (2.0, 15.0)
AMP_SMOOTH_S = 0.5


def amplitude_lane(signal: np.ndarray, channels: Sequence[str], fs: float, series: Mapping, max_sample_s: float = 30.0) -> dict | None:
    """aEEG-like amplitude margins per window of ``series`` (increment 138; measured, not inferred).

    Per window: 2-15 Hz band-pass, rectification, 0.5 s smoothing; 5th / 95th percentile of the envelope per good channel,
    then the median over channels -> ``lo`` / ``hi`` in uV.  Windows flagged as artefact in ``series`` give ``None``.
    Not a replacement for an aEEG device (different filter and compression)."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import sosfiltfilt as _sff

    from ..layer3_features.regional import MAX_PTP_UV, MAX_PTP_UV_SPARSE

    idx = usable_channels(signal, channels)
    if len(idx) < 3 or fs < 2 * AMP_BAND[1] + 1:
        return None
    win_s = float(series["win_s"])
    n, nw = int(win_s * fs), int(series["n_windows"])
    m = int(min(win_s, max_sample_s) * fs)
    max_ptp = MAX_PTP_UV if len(idx) >= 8 else MAX_PTP_UV_SPARSE
    sos = butter(4, AMP_BAND, btype="band", fs=fs, output="sos")
    k = max(1, int(round(AMP_SMOOTH_S * fs)))
    skip = int(min(1.0, 0.25 * m / fs) * fs)
    art = series.get("artefact") or [0] * nw
    lo, hi = [], []
    for w in range(nw):
        x = np.nan_to_num(np.asarray(signal[idx, w * n:w * n + m], dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        good = np.ptp(x, axis=1) <= max_ptp
        if art[w] or not good.any() or x.shape[1] < 3 * k:
            lo.append(None)
            hi.append(None)
            continue
        y = _sff(sos, x[good] - x[good].mean(axis=1, keepdims=True), axis=-1)
        env = uniform_filter1d(np.abs(y), size=k, axis=-1)[:, skip:-skip or None]
        lo.append(round(float(np.median(np.percentile(env, 5, axis=1))), 2))
        hi.append(round(float(np.median(np.percentile(env, 95, axis=1))), 2))
    return {"band": list(AMP_BAND), "win_s": win_s, "lo": lo, "hi": hi,
            "note": "aEEG-like amplitude (2-15 Hz), uV; not a replacement for an aEEG device"}
