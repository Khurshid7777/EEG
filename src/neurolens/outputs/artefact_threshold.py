"""Per-recording artefact threshold (increment 146, docs/preregistration_increment146.md).

thr = clip(K x typical 2-s peak-to-peak, MAX_PTP_UV, ART_CAP_UV): never below the fixed project limit, so ordinary records
are handled exactly as before; high-amplitude records get a raised limit (capped).
"""
from __future__ import annotations

import numpy as np

from ..layer3_features.regional import MAX_PTP_UV

K_TYP, ART_CAP_UV, HIGH_AMP_UV, SEG_S, MAX_SEGS = 4.0, 1000.0, 100.0, 2.0, 2000


def typical_ptp(x: np.ndarray, fs: float, rows=None) -> float | None:
    """Median 2-s peak-to-peak over the given channels (rows) at up to MAX_SEGS evenly spaced segments."""
    seg = int(SEG_S * fs)
    n = x.shape[1]
    if n < seg:
        return None
    starts = np.linspace(0, n - seg, min(MAX_SEGS, max(1, n // seg))).astype(int)
    vals = []
    for a in starts:
        w = np.asarray(x[:, a:a + seg] if rows is None else x[rows, a:a + seg], float)
        ok = np.isfinite(w).all(axis=1)
        if ok.any():
            vals.append(np.ptp(w[ok], axis=1))
    return float(np.median(np.concatenate(vals))) if vals else None


def adaptive_threshold(x: np.ndarray, fs: float, rows=None) -> tuple[float, float | None]:
    typ = typical_ptp(x, fs, rows)
    thr = MAX_PTP_UV if typ is None else float(np.clip(K_TYP * typ, MAX_PTP_UV, ART_CAP_UV))
    return thr, typ
