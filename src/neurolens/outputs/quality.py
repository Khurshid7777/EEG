"""Recording-quality map (increment 144, docs/preregistration_increment144.md): channel x time category codes.

Heuristic thresholds fixed in advance (not tuned on real data).  Scalp electrodes only; not an impedance measurement.
"""
from __future__ import annotations

import base64
from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..layer3_features.regional import MAX_PTP_UV, STANDARD_1020, canonical
from .artefact_threshold import HIGH_AMP_UV, adaptive_threshold
from .dynamics import DISPLAY_ORDER

CODES = ["ok", "missing", "flat", "artefact", "mains", "hf"]
SEG_S, MAX_BINS, MIN_BIN_S = 2.0, 240, 10.0
MISSING_FRAC, FLAT_PTP_UV, FLAT_SEG_FRAC, ART_SEG_FRAC = 0.2, 1.0, 0.5, 0.3
MAINS_RATIO, HF_RMS_UV = 8.0, 5.0


def quality_map(signal: np.ndarray, channels: Sequence[str], fs: float, adaptive: bool = True) -> dict | None:
    fs = float(fs)
    first: dict[str, int] = {}
    for i, c in enumerate(channels):
        k = canonical(c)
        if k in STANDARD_1020 and k not in first:
            first[k] = i
    names = [c for c in DISPLAY_ORDER if c in first]
    if len(names) < 8:
        return None
    seg = int(SEG_S * fs)
    n = signal.shape[1]
    if n < 3 * seg:
        return None
    thr_art, typ = adaptive_threshold(signal, fs, [first[c] for c in names]) if adaptive else (MAX_PTP_UV, None)
    nb = int(min(MAX_BINS, max(1, np.floor(n / fs / MIN_BIN_S))))
    edges = np.linspace(0, n, nb + 1).astype(int)
    f = np.fft.rfftfreq(seg, 1.0 / fs)
    hann = np.hanning(seg)
    nch = len(names)
    cand = [f0 for f0, need in ((50.0, 112.0), (60.0, 130.0)) if fs >= need]
    do_hf = fs >= 100.0
    status = np.zeros((nch, nb), np.uint8)
    psd = np.full((nch, nb, len(f)), np.nan)
    art_or_flat = np.zeros((nch, nb), bool)
    for b in range(nb):
        raw = np.asarray(signal[[first[c] for c in names], edges[b]:edges[b + 1]], float)
        miss = np.mean(~np.isfinite(raw), axis=1)
        x = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        if x.shape[1] < seg:
            continue
        sw = sliding_window_view(x, seg, axis=1)[:, :: seg // 2, :]
        ptp = np.ptp(sw, axis=2)                                           # ch x K
        flat = (ptp <= FLAT_PTP_UV).mean(axis=1) >= FLAT_SEG_FRAC
        art_seg = ptp > thr_art
        art = art_seg.mean(axis=1) >= ART_SEG_FRAC
        for ci in range(nch):
            if miss[ci] > MISSING_FRAC:
                status[ci, b] = 1
            elif flat[ci]:
                status[ci, b] = 2
            elif art[ci]:
                status[ci, b] = 3
            else:
                ok = ~art_seg[ci] & (ptp[ci] > FLAT_PTP_UV)
                if ok.any():
                    s = sw[ci, ok]
                    s = (s - s.mean(axis=1, keepdims=True)) * hann
                    psd[ci, b] = (np.abs(np.fft.rfft(s, axis=1)) ** 2).mean(axis=0)
    f0 = None
    mains_checked = bool(cand)
    if cand:
        cnt = {}
        for c in cand:          # increment 147: f0 only if at least one cell shows a mains peak
            pk = np.nanmean(psd[:, :, (f >= c - 0.5) & (f <= c + 0.5)], axis=2)
            fl = np.nanmedian(psd[:, :, ((f >= c - 5) & (f <= c - 2)) | ((f >= c + 2) & (f <= c + 5))], axis=2)
            cnt[c] = int(np.sum((status == 0) & (pk >= MAINS_RATIO * np.maximum(fl, 1e-30))))
        best = max(cnt, key=cnt.get)
        f0 = best if cnt[best] > 0 else None
    for ci in range(nch):
        for b in range(nb):
            if status[ci, b] != 0 or np.isnan(psd[ci, b]).all():
                continue
            p = psd[ci, b]
            if f0 is not None:
                peak = p[(f >= f0 - 0.5) & (f <= f0 + 0.5)].mean()
                flank = np.median(p[((f >= f0 - 5) & (f <= f0 - 2)) | ((f >= f0 + 2) & (f <= f0 + 5))])
                if peak >= MAINS_RATIO * max(flank, 1e-30):
                    status[ci, b] = 4
                    continue
            if do_hf:
                hm = (f >= 30) & (f <= 45)
                if f0 is not None:
                    hm &= np.abs(f - f0) > 2
                # increment 148: absolute 30-45 Hz RMS (uV), independent of the alpha amplitude
                if hm.any() and np.sqrt(2.0 * p[hm].sum() / (seg * np.sum(hann ** 2))) >= HF_RMS_UV:
                    status[ci, b] = 5
    share = {k: [round(float(np.mean(status[ci] == i)), 3) for ci in range(nch)] for i, k in enumerate(CODES)}
    return {
        "channels": names, "codes": CODES, "n_bins": nb, "bin_s": float(n / fs / nb), "f0": f0, "mains_checked": mains_checked,
        "hf_checked": do_hf, "art_thr_uv": thr_art, "typical_ptp_uv": None if typ is None else round(typ, 1),
        "high_amplitude": bool(typ is not None and typ > HIGH_AMP_UV), "share": share, "ok_share": round(float(np.mean(status == 0)), 3),
        "map": base64.b64encode(np.ascontiguousarray(status).tobytes()).decode("ascii"),
        "note": "heuristic scalp-signal quality categories; not an impedance measurement",
    }
