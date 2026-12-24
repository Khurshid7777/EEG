"""Increment 156: periodic trains put into normal recordings, for training and checking the detector of repeating shapes.

Three kinds of a train: ``real`` - interictal discharges of one vepiset patient (Beijing, CC BY), ``ctrl`` - epochs of the same
patient away from any mark, treated in exactly the same way, ``synth`` - a drawn shape with a drawn field.

    PYTHONPATH=src python scripts/periodic_imitations.py library dev|test OUT.npz       # needs data/vepiset/small/NNN.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, oaconvolve, resample_poly, sosfiltfilt

from neurolens.layer4_detect import periodic_discharges as shapes

ROOT = Path(__file__).resolve().parents[1]
SMALL = ROOT / "data/vepiset/small"             # 19 scalp channels + ECG at 200 Hz, int16 x 0.1 uV, marks ``dis`` (start, end, s)
# patients with enough marked discharges; every second one is for development (fixed before looking at the signals)
PATIENTS = (22, 23, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35, 38, 40, 41, 42, 44, 48, 49, 51, 52, 53, 54, 55, 56, 58, 60, 61, 62, 63, 64,
            65, 66, 67, 69, 70, 71)
XY = {"FP1": (-.3, .95), "FP2": (.3, .95), "F7": (-.8, .6), "F3": (-.4, .5), "FZ": (0, .5), "F4": (.4, .5), "F8": (.8, .6),
      "T3": (-1, 0), "C3": (-.5, 0), "CZ": (0, 0), "C4": (.5, 0), "T4": (1, 0), "T5": (-.8, -.6), "P3": (-.4, -.5), "PZ": (0, -.5),
      "P4": (.4, -.5), "T6": (.8, -.6), "O1": (-.3, -.95), "O2": (.3, -.95)}
PRE, POST = int(.2 * 128), int(.5 * 128)
MIRROR = {a: b for q in ("FP1 FP2", "F7 F8", "F3 F4", "T3 T4", "C3 C4", "T5 T6", "P3 P4", "O1 O2") for a, b in (q.split(), q.split()[::-1])}


def patients(part):
    return PATIENTS[::2] if part == "dev" else PATIENTS[1::2]


def _long(y, t):
    n = t.shape[1]
    e = np.cumsum(np.pad((y ** 2).sum(0), (1, 0)))
    return sum(oaconvolve(y[c], t[c, ::-1], mode="valid") for c in range(len(t))) / np.sqrt((e[n:] - e[:-n]) * (t ** 2).sum() + 1e-9)


def patient_epochs(i):
    """(discharge epochs, control epochs) of a patient: (n, 19, 0.7 s) at 128 Hz, average reference; None if fewer than 6 agree."""
    d = np.load(SMALL / f"{i:03d}.npz")
    ch, x = [c.upper() for c in d["ch"]], d["x"].astype(float) * .1
    x = x[[ch.index(c) for c in shapes.CHANNELS]]
    x = resample_poly(sosfiltfilt(butter(2, [.5, 45], btype="band", fs=200, output="sos"), x - x.mean(0), axis=1), 16, 25, axis=1)
    y = sosfiltfilt(butter(2, [1.5, 30], btype="band", fs=128, output="sos"), x, axis=1)
    sharp = np.zeros_like(y)
    for k in shapes._KERNELS:
        r = np.abs(oaconvolve(y, k[None], mode="same", axes=1))
        sharp = np.maximum(sharp, r / (np.median(r, axis=1, keepdims=True) / .6745 + 1e-6))
    top, at = np.sort(sharp, 0)[-3:].mean(0), []
    for t, u in d["dis"]:
        q, h = int(t * 128), int(.15 * 128)
        if u - t < .3 and q - h - PRE - 20 >= 0 and q + h + POST + 20 <= x.shape[1]:
            at.append(q - h + int(np.argmax(top[q - h:q + h])))
    if len(at) < 6:
        return None
    at = np.array(at)                                                   # keep one kind of discharge and align it
    s = np.stack([y[:, q - 16:q + 21] for q in at]).reshape(at.size, -1)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    k = int(np.argmax((s @ s.T > .5).sum(1)))
    t = y[:, at[k] - 16:at[k] + 21]
    for _ in range(3):
        r, good = _long(y, t), []
        for q in at:
            lo = max(0, q - 16 - 13)
            w = r[lo:q - 16 - 13 + 27]
            if w.max() >= .5:
                good.append(lo + int(np.argmax(w)) + 16)
        if len(good) < 6:
            return None
        t = np.median(np.stack([y[:, q - 16:q + 21] for q in good]), 0)
    ep = np.stack([x[:, q - PRE:q + POST] for q in good])
    rng, marked, no = np.random.default_rng(i), np.zeros(x.shape[1], bool), []
    for a, b in d["dis"]:
        marked[max(0, int((a - 1.5) * 128)):int((b + 1.5) * 128)] = True
    while len(no) < len(good) and marked.mean() < .97:
        q = int(rng.integers(PRE + 10, x.shape[1] - POST - 10))
        if not marked[q]:
            no.append(x[:, q - PRE:q + POST])
    return ep.astype(np.float32), np.array(no, np.float32)


def train_times(rng, hz, cv, seconds):
    t = np.cumsum(np.maximum(rng.normal(1 / hz, cv / hz, int(seconds * hz * 1.6) + 3), .45 / hz))
    t = t[t < seconds]
    return t - t[0]


def drawn(rng, width_ms, uv, kind):
    t, s = np.arange(-PRE, POST) / 128, width_ms / 2355
    g = lambda c, q: np.exp(-(t - c) ** 2 / 2 / q ** 2)  # noqa: E731
    v = {"sharp": -g(0, s) + .4 * g(.06 + 2.2 * s, .06 + s), "biph": -g(0, s) + .7 * g(2.4 * s, s),
         "tri": .4 * g(-2.4 * s, s) - g(0, s) + .6 * g(3 * s, 1.6 * s)}[kind]
    if rng.random() < .25:
        v = -v
    focus = rng.choice(["F7", "T3", "C3", "P3", "F3", "T5", "F8", "T4", "C4", "P4", "F4", "T6"])
    spread = rng.choice([.45, .7, 1.2])
    if rng.random() < .25:                                              # over the whole head
        focus, spread = str(rng.choice(["FZ", "CZ"])), 1.3
    x0, y0 = XY[focus]
    m = np.array([np.exp(-((XY[c][0] - x0) ** 2 + (XY[c][1] - y0) ** 2) / 2 / spread ** 2) for c in shapes.CHANNELS])
    e = (m - m.mean())[:, None] * v[None]
    return e * uv / np.ptp(e, axis=1).max(), str(focus), float(spread)


def insert(x, rng, library, kinds):
    """x: (19, n) at 128 Hz. One train in each equal part of the recording -> (new signal, descriptions, [each train alone])."""
    pats = [f[1:] for f in library if f[0] == "e"]
    level = float(np.median(np.std(sosfiltfilt(shapes._BAND, x, axis=1), axis=1)))
    y, out, alone, slot = x.copy(), [], [], x.shape[1] / 128 / len(kinds)
    for q, kind in enumerate(rng.permutation(kinds)):
        kind, hz = str(kind), float(np.exp(rng.uniform(np.log(.5), np.log(2.5))))
        cv, seconds, uv = float(rng.choice([.05, .1, .2])), float(rng.choice([12, 20, 35])), float(rng.choice([50, 80, 120, 180]))
        t0 = q * slot + rng.uniform(5, slot - seconds - 5)
        times, info = train_times(rng, hz, cv, seconds), {}
        if kind == "synth":
            info = {"width_ms": float(rng.uniform(35, 120)), "shape": str(rng.choice(["sharp", "biph", "tri"]))}
            e, info["focus"], info["spread"] = drawn(rng, info["width_ms"], uv, info["shape"])
            epochs = [e * rng.uniform(.75, 1.25) for _ in times]
        else:
            p = str(rng.choice(pats))
            info, lib = {"patient": p}, library[("e" if kind == "real" else "n") + p]
            scale = uv / np.median(np.ptp(np.median(library["e" + p], 0), axis=1).max())
            line, ramp, epochs = np.linspace(0, 1, PRE + POST), np.arange(PRE + POST), []
            taper = np.minimum(1, np.minimum(ramp, ramp[::-1]) / 12.)
            for j in rng.integers(0, len(lib), len(times)):
                e = lib[j]
                epochs.append((e - (e[:, :3].mean(1)[:, None] * (1 - line) + e[:, -3:].mean(1)[:, None] * line)) * taper * scale)
        one = np.zeros_like(x)
        for t, e in zip(times, epochs):
            i = int((t0 + t) * 128)
            one[:, i - PRE:i + POST] += e
        y += one
        alone.append(one)
        out.append({"kind": kind, "hz": hz, "cv": cv, "dur": float(times[-1]), "n": len(times), "uv": uv, "level": level, "t0": t0,
                    "t1": t0 + float(times[-1]), **info})
    return y, out, alone


def lasting(x, rng, library, seconds, low=.5, high=2.5, level_ratio=(7, 15), drawn_share=.25, both_share=.3):
    """x: (19, n) at 128 Hz. One train that goes on for ``seconds`` at a random place (increment 159: status epilepticus, where the
    discharges fill the recording). ``both_share`` of the real ones are made bilateral by adding their mirror image -> (the train alone, description with the times of the discharges)."""
    pats = [f[1:] for f in library if f[0] == "e"]
    level = float(np.median(np.std(sosfiltfilt(shapes._BAND, x, axis=1), axis=1)))
    hz, cv = float(np.exp(rng.uniform(np.log(low), np.log(high)))), float(rng.choice([.05, .1, .2]))
    uv, t0 = level * float(rng.uniform(*level_ratio)), float(rng.uniform(0, max(0, x.shape[1] / 128 - seconds)))
    times, info = t0 + .5 + train_times(rng, hz, cv, seconds - 1), {"kind": "real"}
    if rng.random() < drawn_share:
        info = {"kind": "synth", "width_ms": float(rng.uniform(35, 120))}
        e, _, _ = drawn(rng, info["width_ms"], uv, str(rng.choice(["sharp", "biph", "tri"])))
        epochs = [e * rng.uniform(.75, 1.25) for _ in times]
    else:
        info["patient"] = p = str(rng.choice(pats))
        lib, line, ramp = library["e" + p], np.linspace(0, 1, PRE + POST), np.arange(PRE + POST)
        if rng.random() < both_share:
            info["kind"], lib = "both", lib + lib[:, [shapes.CHANNELS.index(MIRROR.get(c, c)) for c in shapes.CHANNELS]]
        scale, taper = uv / np.median(np.ptp(np.median(lib, 0), axis=1).max()), np.minimum(1, np.minimum(ramp, ramp[::-1]) / 12.)
        epochs = [(e - (e[:, :3].mean(1)[:, None] * (1 - line) + e[:, -3:].mean(1)[:, None] * line)) * taper * scale
                  for e in lib[rng.integers(0, len(lib), len(times))]]
    one, kept = np.zeros_like(x), []
    for t, e in zip(times, epochs):
        i = int(t * 128)
        if i >= PRE and i + POST <= x.shape[1]:
            one[:, i - PRE:i + POST] += e
            kept.append(i / 128)
    return one, {**info, "hz": hz, "cv": cv, "uv": uv, "level": level, "t0": kept[0], "t1": kept[-1], "times": kept}


def overlaps(e0, e1, t):
    """The event covers most of the train (or of 12 s of it)."""
    return min(e1, t["t1"]) - max(e0, t["t0"]) > .6 * min(12, t["dur"])


if __name__ == "__main__":
    _, part, dst = sys.argv[1:4]
    lib = {}
    for i in patients(part):
        r = patient_epochs(i)
        print(i, None if r is None else len(r[0]))
        if r is not None:
            lib[f"e{i}"], lib[f"n{i}"] = r
    np.savez(dst, **lib)
    print(json.dumps({"patients": len(lib) // 2}))
