"""Pulse and pressure of ten healthy people when they stand up (PhysioNet prcp 1.0.0, Open Data Commons Attribution v1.0), averaged (increment 214).

    python -I scripts/stand_samples.py DIR_WITH_RECORDS OUT.json     the group mean only; no curve of one person is kept"""
import json
import sys
from pathlib import Path

import numpy as np

FS, NAMES = 250, "12726 12734 12744 12754 12755 12814 12815 12819 12821 13960".split()
T = np.arange(-30, 121)


def notes(path: Path) -> list:
    a, i, t, out = np.fromfile(path, dtype="<u2"), 0, 0, []
    while i < len(a) and a[i]:
        c, d = int(a[i]) >> 10, int(a[i]) & 1023
        i += 1
        if c == 59:
            t, i = t + (int(a[i]) << 16) + int(a[i + 1]), i + 2
        elif c == 63:
            out[-1][1], i = a[i:i + (d + 1) // 2].tobytes()[:d].decode("latin1").strip("\x00"), i + (d + 1) // 2
        elif c not in (60, 61, 62):
            t += d
            out.append([t, ""])
    return out


def per_second(at, v, t0):
    """Median of the beats within 2 s either side; None-like nan where there are fewer than two."""
    return np.array([np.median(v[m]) if (m := np.abs(at - (t0 + s)) <= 2).sum() >= 2 else np.nan for s in T])


def record(root: Path, r: str) -> list:
    x = np.fromfile(root / f"{r}.dat", dtype="<i2").reshape(-1, 3)
    p, out = (x[:, 0] - 4) / 64.02, []
    beats = np.array([t for t, _ in notes(root / f"{r}.wabp")]) if r != "12821" else None
    marks = notes(root / f"{r}.anI")
    shift = next((t for t, n in marks if t > 1e9), 0)           # one file counts its time from a far start
    if beats is None:
        b = np.array([t for t, _ in notes(root / f"{r}.wabp")])
        beats = b - (shift if b.max() > 1e9 else 0)
    beats = beats[(beats > 0) & (beats < len(p) - FS)]
    gap = np.diff(beats) / FS
    hi = np.array([p[a:a + int(.5 * FS)].max() for a in beats[:-1]])
    lo = np.array([p[max(0, a - int(.15 * FS)):a + int(.1 * FS)].min() for a in beats[:-1]])
    hr = 60 / gap
    good = (hr > 35) & (hr < 190) & (hi - lo > 15) & (hi < 230) & (lo > 30)
    at = beats[:-1][good] / FS
    for t, n in marks:
        if "stand" in n.lower():
            t0 = (t - shift if t > 1e9 else t) / FS
            c = np.array([per_second(at, v[good], t0) for v in (hr, hi, lo)])
            if np.isnan(c).mean() < .15:
                out.append(c)
    return out


if __name__ == "__main__":
    root, people, n = Path(sys.argv[1]), [], 0
    for r in NAMES:
        s = record(root, r)
        n += len(s)
        print(r, len(s), [[round(float(np.nanmean(c[k][a:b]))) for k in range(3) for a, b in ((0, 25), (38, 46), (90, 150))] for c in s])
        if s:
            people.append(np.nanmean(s, axis=0))
    m = np.nanmean(people, axis=0)
    Path(sys.argv[2]).write_text(json.dumps({"from": int(T[0]), "people": len(people), "stands": n, "hr": m[0].round(1).tolist(), "sbp": m[1].round(1).tolist(), "dbp": m[2].round(1).tolist()}), encoding="utf-8")
    print(len(people), n, m[:, [10, 35, 40, 45, 50, 60, 90, 140]].round().tolist())
