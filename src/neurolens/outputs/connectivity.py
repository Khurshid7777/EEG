"""Cell-level connectivity matrix for the regional page (increment 143, docs/preregistration_increment143.md).

Cells = lobe x hemisphere (as in the spectrogram); the cell signal is the mean of its channels in the recording's own reference
(no re-referencing: a common-average reference smears a coupled source onto uncoupled cells, see amendment A1).  Main metric: lagged coherence |Im coherency| (Nolte 2004), insensitive to
zero-lag (volume-conducted) shared signal; second metric: magnitude-squared coherence (MSC).  Scalp view only: not source
connectivity, not causal, not calibrated against clinical norms.
"""
from __future__ import annotations

import base64
from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..layer3_features.regional import MAX_PTP_UV, REGIONS, canonical, usable_channels
from .artefact_threshold import adaptive_threshold

CONN_BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
SEG_S, MAX_BINS, MIN_SEG, MIN_BIN_S = 2.0, 240, 3, 10.0
MISSING = 255


def _q(a: np.ndarray) -> np.ndarray:
    out = np.full(a.shape, MISSING, np.uint8)
    ok = np.isfinite(a)
    out[ok] = np.clip(np.round(a[ok] * 254), 0, 254).astype(np.uint8)
    return out


def _metrics(S: np.ndarray, fmask: dict[str, np.ndarray], iu) -> np.ndarray:
    """S: cells x cells x F summed cross-spectra -> (2, bands, pairs): [lagged coherence, MSC] band means."""
    P = np.real(np.einsum("ccf->cf", S))
    den = np.sqrt(P[:, None, :] * P[None, :, :]) + 1e-30
    coh = S / den
    out = np.zeros((2, len(fmask), len(iu[0])))
    for b, m in enumerate(fmask.values()):
        out[0, b] = np.abs(coh.imag)[:, :, m].mean(axis=2)[iu]
        out[1, b] = (np.abs(coh) ** 2)[:, :, m].mean(axis=2)[iu]
    return out


def cell_connectivity(signal: np.ndarray, channels: Sequence[str], fs: float, adaptive: bool = True) -> dict | None:
    idx = usable_channels(signal, channels)
    if len(idx) < 8:
        return None
    names = [canonical(channels[i]) for i in idx]
    cells: list[tuple[str, str, list[int]]] = []
    for lobe, chans in REGIONS.items():
        for side, odd in (("L", 1), ("R", 0)):
            ci = [names.index(c) for c in chans if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if ci:
                cells.append((lobe, side, ci))
    if len(cells) < 4:
        return None
    fs = float(fs)
    thr_art = adaptive_threshold(signal, fs, idx)[0] if adaptive else MAX_PTP_UV
    n = signal.shape[1]
    seg = int(SEG_S * fs)
    if n < seg * MIN_SEG:
        return None
    dur = n / fs
    nb = int(min(MAX_BINS, max(1, np.floor(dur / MIN_BIN_S))))
    edges = np.linspace(0, n, nb + 1).astype(int)
    f = np.fft.rfftfreq(seg, 1.0 / fs)
    fmask = {k: (f >= lo) & (f < hi) for k, (lo, hi) in CONN_BANDS.items()}
    hann = np.hanning(seg)
    nc, nf = len(cells), len(f)
    iu = np.triu_indices(nc, 1)
    Sw = np.zeros((nc, nc, nf), complex)
    kw = 0
    win = np.full((2, nb, len(CONN_BANDS), len(iu[0])), np.nan)
    nseg = np.zeros(nb, int)
    for b in range(nb):
        x = np.nan_to_num(np.asarray(signal[idx, edges[b]:edges[b + 1]], float), nan=0.0)
        if x.shape[1] < seg:
            continue
        sw = sliding_window_view(x, seg, axis=1)[:, :: seg // 2, :]          # ch x K x seg
        good = np.ptp(sw, axis=2).max(axis=0) <= thr_art                  # drop a segment if any channel is an artefact
        sw = sw[:, good, :]
        K = sw.shape[1]
        nseg[b] = K
        if K == 0:
            continue
        cs = np.stack([sw[ci].mean(axis=0) for _, _, ci in cells])            # cell x K x seg
        cs = (cs - cs.mean(axis=2, keepdims=True)) * hann
        X = np.fft.rfft(cs, axis=2)                                           # cell x K x F
        S = np.einsum("ckf,dkf->cdf", X, X.conj())
        Sw += S
        kw += K
        if K >= MIN_SEG:
            win[:, b] = _metrics(S, fmask, iu)
    if kw < MIN_SEG:
        return None
    whole = _metrics(Sw, fmask, iu)
    return {
        "cells": [{"lobe": lb, "side": sd} for lb, sd, _ in cells],
        "bands": {k: list(v) for k, v in CONN_BANDS.items()},
        "metrics": ["lagged", "msc"],
        "n_bins": nb, "seg_s": SEG_S, "n_seg_whole": int(kw), "n_seg": nseg.tolist(),
        "whole": _q(whole).ravel().tolist(),
        "win": base64.b64encode(np.ascontiguousarray(_q(win)).tobytes()).decode("ascii"),
        "art_thr_uv": thr_art,
        "note": "scalp-level lagged coherence |Im coherency| and MSC; not source connectivity",
    }
