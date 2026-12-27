"""Which frequencies the recording really holds (increment 169): read from the signal, because the filter note in a file header can be
wrong. Median spectrum over channels and 4-s windows; each sign compares two bands. docs/preregistration_increment169.md (amendment 1)."""
from __future__ import annotations

import numpy as np

WINDOW_S, MIN_WINDOWS = 4.0, 8
# name: (band, band it is compared with, threshold in dB: the sign is on below it)
SIGNS = {"slow_weak": ((.5, 1.0), (2.0, 4.0), 6.0),      # the slowest waves (below ~1 Hz) are weakened
         "delta_cut": ((1.0, 2.0), (4.0, 8.0), -4.5),    # waves below ~4 Hz are cut
         "fast_weak": ((40.0, 46.0), (20.0, 30.0), -12.0),  # above ~40 Hz is cut; 46: clear of the 50 Hz mains
         "beta_cut": ((30.0, 40.0), (12.0, 20.0), -24.0)}   # above ~20 Hz is cut
# After these the program's conclusion was often different (>= 10% of recordings, increment 169), so none is given.
STRONG = ("delta_cut", "beta_cut")


def band_passport(x: np.ndarray, fs: float) -> dict:
    """{"checked": bool, "flags": [names], "values": {name: dB or None}}. x: EEG channels, as recorded (before any filter of ours).
    A sign whose bands do not fit under the sampling rate has the value None and is never on."""
    none = {"checked": False, "flags": [], "values": {k: None for k in SIGNS}}
    n = int(WINDOW_S * fs)
    if n < 8 or x.ndim != 2 or x.shape[1] // n < MIN_WINDOWS:
        return none
    w, ps = np.hanning(n), []
    for a in range(0, x.shape[1] - n + 1, n):
        g = np.asarray(x[:, a:a + n], float)
        p = np.median(np.abs(np.fft.rfft((g - g.mean(1, keepdims=True)) * w, axis=1)) ** 2, axis=0)
        ps.append(p)
    p = np.median(ps, axis=0)
    if not np.any(p > 0):
        return none
    f = np.fft.rfftfreq(n, 1 / fs)

    def level(lo, hi):
        m = (f >= lo) & (f < hi)
        return 10 * np.log10(np.mean(p[m]) + 1e-30)

    values = {k: round(float(level(*a) - level(*b)), 1) if max(a[1], b[1]) <= .47 * fs else None for k, (a, b, _) in SIGNS.items()}
    return {"checked": True, "values": values, "flags": [k for k, v in values.items() if v is not None and v < SIGNS[k][2]]}
