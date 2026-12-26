"""Readers of the two open ECG sets of PhysioNet used in increment 163 (WFDB files, no extra package)."""
from pathlib import Path

import numpy as np

BEATS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 30, 34, 35, 38, 41}       # WFDB codes that mark a heartbeat
MITDB_FLUTTER = {"207"}                                                          # the only record with ventricular flutter


def mitdb(root, name):
    """(first channel, fs, times of the marked beats, stretches of ventricular flutter)."""
    b = np.fromfile(Path(root) / f"{name}.dat", np.uint8).astype(np.int32).reshape(-1, 3)
    x = b[:, 0] + ((b[:, 1] & 15) << 8)                                          # format 212, two channels
    x = np.where(x > 2047, x - 4096, x).astype(float)
    a = np.fromfile(Path(root) / f"{name}.atr", "<u2")
    t, i, beats, flutter, on = 0, 0, [], [], None
    while i < len(a) and a[i]:
        code, step = int(a[i]) >> 10, int(a[i]) & 1023
        i += 1
        if code == 59:                                                           # SKIP: a long interval in the next two words
            t += (int(a[i]) << 16) + int(a[i + 1])
            i += 2
        elif code == 63:                                                         # AUX: text
            i += (step + 1) // 2
        elif code in (60, 61, 62):                                               # NUM, SUB, CHN
            continue
        else:
            t += step
            if code in BEATS:
                beats.append(t)
            elif code == 32:
                on = t
            elif code == 33 and on is not None:
                flutter.append((on / 360, t / 360))
    return x, 360.0, np.asarray(beats) / 360, flutter


def szdb(root):
    """{record: [(start, end) of the seizures, s]}"""
    out = {}
    for line in (Path(root) / "times.seize").read_text().split("\n"):
        w = line.split()
        if len(w) == 3:
            out.setdefault(w[0], []).append(tuple(sum(int(v) * k for v, k in zip(h.split(":"), (3600, 60, 1))) for h in w[1:]))
    return out


def szdb_ecg(root, name):
    return np.fromfile(Path(root) / f"{name}.dat", "<i2").astype(float), 200.0
