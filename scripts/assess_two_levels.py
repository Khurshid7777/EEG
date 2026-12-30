"""Increment 190: seizure alarms of the monitor in two levels. No alarm is dropped: a weak one is yellow until it gets stronger or lasts.

    python scripts/assess_two_levels.py choose FEATURES_DIR
    python scripts/assess_two_levels.py test LEVEL SECONDS FEATURES_DIR [NORMALS_DIR ...]
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
WEAK, RUN, STEP = 0.7, 5, 5


def curve(path):
    """(file, smoothed probability per second as the monitor has it, time of its first value)"""
    from assess_loud_monitor import LOUD, setup
    from neurolens.layer4_detect import ml_ictal as M

    d = pickle.load(open(path, "rb"))
    if "f" in d:
        f = d["f"]
        d = {**{k: np.asarray(getattr(f, k), float) for k in ("epoch_rms", "epoch_band_conc", "epoch_domfreq")}, "epoch_relpow": {k: np.asarray(v, float) for k, v in f.epoch_relpow.items()}}
    X = M.StreamingFeaturizer(LOUD).push(d["epoch_rms"], d["epoch_band_conc"], d["epoch_domfreq"], d["epoch_relpow"])
    return d.get("file", path.stem), M._causal_mean(setup()[0].predict_proba(X), M.SMOOTH_EPOCHS)


def spans(p, level, seconds):
    """Of every run of alarm: (first second of the alarm, end, second when it turned red or None)"""
    on = np.concatenate([[0], (p >= WEAK).astype(int), [0]])
    out = []
    for a, b in zip(np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]):
        if b - a < RUN:
            continue
        strong = next((i + 1 for i in range(a + RUN - 1, b) if p[i - RUN + 1:i + 1].min() >= level), None)
        long = a + seconds if b - a >= seconds else None
        red = min([t for t in (strong, long) if t is not None], default=None)
        out.append((a + RUN, b, red))
    return out


def merged(times, gap=95):
    n, last = 0, -1e9
    for t in sorted(times):
        n += t - last > gap
        last = t
    return n


def score(curves, truth, level, seconds):
    found = red = n = other = other_red = 0
    late = []
    for f, p in curves:
        s, sz = spans(p, level, seconds), truth.get(f, [])
        near = lambda t: any(a - 30 <= t <= b + 60 for a, b in sz)  # noqa: E731
        for a, b in sz:
            n += 1
            first = [x[0] for x in s if a - 30 <= x[0] <= b + 60]
            strong = [x[2] for x in s if x[2] is not None and a - 30 <= x[2] <= b + 60]
            found += bool(first)
            red += bool(strong)
            if first and strong:
                late.append(min(strong) - min(first))
        other += merged([x[0] for x in s if not near(x[0])])
        other_red += merged([x[2] for x in s if x[2] is not None and not near(x[2])])
    return {"n": n, "found": found, "red": red, "other": other, "other_red": other_red, "late": late, "h": sum(len(p) for _, p in curves) / 3600}


def truths():
    from assess_alarm_reference import seizures

    out = {}
    for f, a, b in seizures():
        out.setdefault(f.name, []).append((a, b))
    return out


def tell(name, r):
    late = f"{np.median(r['late']):.0f} s (worst {max(r['late']):.0f})" if r["late"] else "-"
    print(f"{name}: seizures {r['n']}, any alarm {r['found']}, red {r['red']}, red later by {late}; other alarms {r['other'] / r['h']:.2f}/h, red {r['other_red'] / r['h']:.2f}/h ({r['other']} -> {r['other_red']}) in {r['h']:.1f} h")


def load(folder, skip=()):
    with ProcessPoolExecutor(4) as pool:
        return list(pool.map(curve, [p for p in sorted(Path(folder).glob("*.pkl")) if not any(s in p.name for s in skip)]))


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        C, T = load(sys.argv[2]), truths()
        for seconds in (15, 20, 30, 9999):
            for level in (0.75, 0.8, 0.85):
                tell(f"level {level}, or {seconds} s", score(C, T, level, seconds))
    else:
        level, seconds, T = float(sys.argv[2]), int(sys.argv[3]), truths()
        C = load(sys.argv[4])
        by = partial(score, truth=T, level=level, seconds=seconds)
        for who in sorted({f[:4] for f, _ in C}):
            tell(who, by([c for c in C if c[0][:4] == who]))
        tell("all", by(C))
        for q in sys.argv[5:]:
            tell(q, by(load(q, ("abnormal",))))
