"""Readers of the open ECG sets of PhysioNet used in increment 163 (WFDB files, no extra package)."""
from pathlib import Path

import numpy as np

BEATS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 30, 34, 35, 38, 41}       # WFDB codes that mark a heartbeat
MITDB_FLUTTER = {"207"}                                                          # the only record with ventricular flutter


def format212(path):
    """First of the two channels."""
    b = np.fromfile(path, np.uint8).astype(np.int32)
    b = b[: len(b) // 3 * 3].reshape(-1, 3)
    x = b[:, 0] + ((b[:, 1] & 15) << 8)
    return np.where(x > 2047, x - 4096, x).astype(float)


def marks(path):
    """Sample numbers of the marked beats and stretches of ventricular flutter."""
    a = np.fromfile(path, "<u2")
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
                flutter.append((on, t))
    return np.asarray(beats, float), flutter


def mitdb(root, name, fs=360.0):
    """(first channel, fs, times of the marked beats, stretches of ventricular flutter)."""
    beats, flutter = marks(Path(root) / f"{name}.atr")
    return format212(Path(root) / f"{name}.dat"), fs, beats / fs, [(a / fs, b / fs) for a, b in flutter]


def edb(root, name):
    """European ST-T database: the same files at 250 Hz."""
    return mitdb(root, name, 250.0)


def incartdb(root, name):
    """St Petersburg INCART: lead II of twelve, 257 Hz."""
    beats, flutter = marks(Path(root) / f"{name}.atr")
    return np.fromfile(Path(root) / f"{name}.dat", "<i2").reshape(-1, 12)[:, 1].astype(float), 257.0, beats / 257, [(a / 257, b / 257) for a, b in flutter]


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
