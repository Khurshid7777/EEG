"""Brain and muscle in one recording (docs/increment232_protocol.md). WAY-EEG-GAL, CC0.

    python scripts/assess_brain_muscle.py person OUT.json WS_Pk_S1.mat WS_Pk_S2.mat     one person, curves and numbers
    python scripts/assess_brain_muscle.py group OUT.json ...                              the four suppositions"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS, FM, STEP = 500, 4000, 25                  # EEG, muscle; the curves keep 20 points per second
NEAR = {"C3": ("FC5", "FC1", "CP5", "CP1"), "C4": ("FC2", "FC6", "CP2", "CP6")}
T = np.arange(-1.5, 2.5, STEP / FS)


def band(x, lo, hi, fs, order=4):
    return sosfiltfilt(butter(order, [lo, hi], "band", fs=fs, output="sos"), x, axis=0)


def smooth(x, n):
    return np.apply_along_axis(lambda v: np.convolve(v, np.ones(n) / n, "same"), 0, x)


def onset(env, led):
    """The first moment after the light when a muscle stays 5 SD above its rest for 50 ms; seconds, or None. env: 500 per second."""
    rest = env[int((led - 1.5) * FS):int((led - .5) * FS)]
    up = env > rest.mean(0) + 5 * rest.std(0)
    need, first = int(.05 * FS), []
    for m in range(env.shape[1]):
        run = np.convolve(up[:, m], np.ones(need), "valid") >= need
        k = np.flatnonzero(run[int(led * FS):])
        if len(k):
            first.append(led + k[0] / FS)
    return min(first) if first else None


def person(files):
    from scipy.io import loadmat

    rng, P, M, late, hold, size = np.random.default_rng(0), {"C3": [], "C4": []}, [], [], [], {"C3": [], "C4": []}
    seen = 0
    for f in files:
        w = loadmat(f, squeeze_me=True, struct_as_record=False)["ws"]
        names = [str(x) for x in w.names.eeg]
        for x in w.win:
            seen += 1
            led, eeg = float(x.LEDon), band(np.asarray(x.eeg, float), .5, 45, FS)
            emg = np.abs(band(np.asarray(x.emg, float), 20, 450, FM))
            n = len(emg) // 8
            env = smooth(emg[:n * 8].reshape(n, 8, -1).mean(1), 10)
            on = onset(env, led)
            if on is None or (on + 2.5) * FS > min(len(eeg), n):
                continue
            late.append(on - led)
            at = ((on + T) * FS).astype(int)
            r0, r1 = int((led - 1.5) * FS), int((led - .5) * FS)
            for c in P:
                lap = eeg[:, names.index(c)] - eeg[:, [names.index(q) for q in NEAR[c]]].mean(1)
                b = band(lap, 8, 30, FS)
                size[c].append(np.ptp(b[r0:int((led + 2.5) * FS)]))
                p = smooth(b[:, None] ** 2, int(.1 * FS))[:, 0]
                P[c].append((p[at], p[r0:r1].mean()))
                if c == "C3":
                    off = int(float(x.LEDoff) * FS)
                    hold.append((lap[off - FS * 2:off], emg[:n * 8, 4].reshape(n, 8).mean(1)[off - FS * 2:off]))
            M.append(env[at][:, [3, 4]] / env[r0:r1][:, [3, 4]].mean(0))
    # a trial three times rougher than usual for this person is left out
    good = [i for i in range(len(late)) if all(size[c][i] <= 3 * np.median(size[c]) for c in P)]
    P, M, late, hold = {c: [v[i] for i in good] for c, v in P.items()}, [M[i] for i in good], [late[i] for i in good], [hold[i] for i in good]
    rel = {c: np.mean([a for a, _ in v], 0) / np.mean([b for _, b in v]) for c, v in P.items()}
    mean = lambda c, a, b: float(rel[c][(T >= a) & (T < b)].mean() - 1)  # noqa: E731
    seg = lambda k: np.fft.rfft(np.stack([h[k][i:i + FS] - h[k][i:i + FS].mean() for h in hold for i in (0, FS)]) * np.hanning(FS), axis=1)[:, 15:31]  # noqa: E731
    X, Y = seg(0), seg(1)
    coh = lambda a, b: float((np.abs((a * b.conj()).sum(0)) ** 2 / ((np.abs(a) ** 2).sum(0) * (np.abs(b) ** 2).sum(0))).mean())  # noqa: E731
    null = [coh(X, Y[rng.permutation(len(Y))]) for _ in range(500)]
    return {"person": int(w.participant), "trials": len(late), "seen": seen, "late": float(np.median(late)), "c3": mean("C3", 0, .5), "c4": mean("C4", 0, .5), "before": mean("C3", -.3, -.1), "coh": coh(X, Y), "limit": float(np.quantile(null, .95)),
            "t": [round(float(x), 2) for x in T], "C3": [round(float(x), 3) for x in rel["C3"]], "C4": [round(float(x), 3) for x in rel["C4"]], "extensor": [round(float(x), 2) for x in np.mean(M, 0)[:, 0]], "hand": [round(float(x), 2) for x in np.mean(M, 0)[:, 1]]}


def group(rows):
    """The suppositions of the protocol, the first person is left out; the person shown is the one nearest to the mean."""
    r = [x for x in rows if x["person"] != 1]
    m = float(np.mean([x["c3"] for x in r]))
    return {"n": len(r), "h1": sum(x["c3"] <= -.10 for x in r), "h2": sum(x["c3"] < x["c4"] for x in r), "h3": sum(x["before"] <= -.05 for x in r), "h4": sum(x["coh"] > x["limit"] for x in r),
            "mean_c3": m, "mean_c4": float(np.mean([x["c4"] for x in r])), "mean_before": float(np.mean([x["before"] for x in r])), "trials": sum(x["trials"] for x in r), "seen": sum(x["seen"] for x in r), "shown": min(r, key=lambda x: abs(x["c3"] - m))["person"]}


if __name__ == "__main__":
    if sys.argv[1] == "person":
        Path(sys.argv[2]).write_text(json.dumps(person(sys.argv[3:])))
    else:
        print(json.dumps(group([json.loads(Path(f).read_text()) for f in sys.argv[3:]]), indent=1))
