"""State-change (episode boundary) detector on regional band-power series (increment 108).

Pre-registered: docs/preregistration_increment108.md.  Features are the log10 absolute band power (delta, theta, alpha, beta)
of the lobe x hemisphere cells in 10-s windows; each series is normalised robustly over the record; the statistic is the RMS
(in robust-z units) of the difference between the means of the L windows after and before a time point; boundaries are the
points with the statistic >= theta, with non-maximum suppression over ``min_sep`` windows.  Offline (whole-record normalisation).
Descriptive aid: it says *when* the picture changed, not why.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .regional import REGIONS

BANDS = ("delta", "theta", "alpha", "beta")
L_WIN, MIN_SEP = 3, 6


def features_from_series(series: Mapping) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(features [n_cells*4, n_windows], artefact [n_windows], names) from ``regional_series`` output; NaN where a cell is fully rejected."""
    names = series["channels"]
    cells, labels = [], []
    for lobe, chans in REGIONS.items():
        for side, odd in (("L", 1), ("R", 0)):
            idx = [names.index(c) for c in chans if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if idx:
                cells.append(idx)
                labels.append(f"{lobe}_{side}")
    n = series["n_windows"]
    rows, fnames = [], []
    bad = series.get("bad_windows_by_channel", {})
    for b in BANDS:
        A = np.asarray(series["log10_abs"][b], float).copy()
        for ch, w in bad.items():
            if ch in names and w:
                A[names.index(ch), list(w)] = np.nan
        for idx, lab in zip(cells, labels):
            with np.errstate(all="ignore"):
                rows.append(np.nanmean(A[idx], axis=0))
            fnames.append(f"{lab}:{b}")
    F = np.array(rows)
    art = np.array(series["artefact"], bool) | ~np.isfinite(F).all(axis=0)
    return F, art, fnames


def _fill(F: np.ndarray, art: np.ndarray) -> np.ndarray | None:
    ok = ~art
    if ok.sum() < max(2 * L_WIN + 2, 0.5 * F.shape[1]):
        return None
    t = np.arange(F.shape[1])
    out = F.copy()
    for i in range(F.shape[0]):
        out[i] = np.interp(t, t[ok], F[i, ok])
    return out


def robust_z(F: np.ndarray) -> np.ndarray:
    med = np.median(F, axis=1, keepdims=True)
    mad = np.median(np.abs(F - med), axis=1, keepdims=True) * 1.4826
    return (F - med) / np.maximum(mad, 1e-6)


def change_series(Z: np.ndarray, L: int = L_WIN) -> np.ndarray:
    """D[t] for t = L..n-L (NaN elsewhere): RMS over features of mean(Z[:, t:t+L]) - mean(Z[:, t-L:t])."""
    n = Z.shape[1]
    D = np.full(n, np.nan)
    c = np.concatenate([np.zeros((Z.shape[0], 1)), np.cumsum(Z, axis=1)], axis=1)
    for t in range(L, n - L + 1):
        after = (c[:, t + L] - c[:, t]) / L
        before = (c[:, t] - c[:, t - L]) / L
        D[t] = float(np.sqrt(np.mean((after - before) ** 2)))
    return D


def detect_state_changes(F: np.ndarray, art: np.ndarray, theta: float, L: int = L_WIN, min_sep: int = MIN_SEP) -> dict:
    """Boundaries as window indices t (a boundary lies between windows t-1 and t) with their statistic."""
    filled = _fill(F, art)
    if filled is None:
        return {"boundaries": [], "D": [], "valid": False}
    D = change_series(robust_z(filled), L)
    order = [i for i in np.argsort(-np.nan_to_num(D, nan=-1.0)) if np.isfinite(D[i]) and D[i] >= theta]
    chosen: list[int] = []
    for i in order:
        if all(abs(i - j) >= min_sep for j in chosen):
            chosen.append(int(i))
    chosen.sort()
    return {"boundaries": [{"t": t, "D": round(float(D[t]), 3)} for t in chosen], "D": [None if not np.isfinite(x) else round(float(x), 3) for x in D], "valid": True}
