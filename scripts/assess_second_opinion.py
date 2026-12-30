"""Increment 191, amendment: the new model as a second opinion. Every alarm of the present model stays; it is red when the new one agrees.

    python scripts/assess_second_opinion.py choose CV.pkl
    python scripts/assess_second_opinion.py test LEVEL NEW.json TEST_DIR NORMALS_DIR TEST19_DIR
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
RED_AFTER = 30      # s: an alarm that lasts that long is red without any opinion


def spans(old, new, level, run=5):
    """(alarm, end, second when red or None): red once the new model is at the level at any second of the run (up to then)."""
    on = np.concatenate([[0], (old >= 0.7).astype(int), [0]])
    out = []
    for a, b in zip(np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]):
        if b - a >= run:
            yes = np.flatnonzero(new[a:b] >= level)
            t = [max(a + run, a + int(yes[0]) + 1)] if len(yes) else []
            if b - a >= RED_AFTER:
                t.append(a + RED_AFTER)
            out.append((a + run, b, min(t) if t else None))
    return out


def merged(times):
    n, last = 0, -1e9
    for t in sorted(times):
        n += t - last > 95
        last = t
    return n


def score(items, level):
    """items: (file, seizures, old, new)"""
    r = {k: 0 for k in ("n", "found", "red", "other", "other_red")}
    late, h = [], 0.0
    for _, sz, old, new in items:
        s = spans(old, new, level)
        near = lambda t: any(a - 30 <= t <= b + 60 for a, b in sz)  # noqa: E731
        for a, b in sz:
            first = [x[0] for x in s if x[1] >= a - 30 and x[0] <= b + 60]
            red = [x[2] for x in s if x[2] is not None and x[2] >= a - 30 and x[2] <= b + 60]
            r["n"], r["found"], r["red"] = r["n"] + 1, r["found"] + bool(first), r["red"] + bool(red)
            if first and red:
                late.append(max(0, min(red) - max(min(first), a - 30)))
        r["other"] += merged([x[0] for x in s if not near(x[0])])
        r["other_red"] += merged([x[2] for x in s if x[2] is not None and not near(x[2])])
        h += len(old) / 3600
    return {**r, "h": h, "late": late}


def tell(name, r):
    print(f"{name}: found {r['found']} of {r['n']}, red {r['red']} ({100 * r['red'] / max(1, r['found']):.0f}%), red later by {np.median(r['late'] or [0]):.0f} s, 90% within {np.percentile(r['late'] or [0], 90):.0f}, worst {max(r['late'] or [0])}; "
          f"others {r['other'] / r['h']:.2f} -> red {r['other_red'] / r['h']:.2f}/h ({100 * (1 - r['other_red'] / max(1, r['other'])):.0f}% fewer)")
    return r


def one(job):
    from test_monitor_model import whole

    f, s, (old, new) = whole(job)
    return f, s, old, new


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        from train_monitor_model import smooth

        d = pickle.load(open(sys.argv[2], "rb"))
        move = np.log(.7 / .3) - np.log(.72 / .28)                      # the scale of the saved model

        def scale(p):
            p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
            return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + move)))
        items = [(f, sz, smooth(np.asarray(a, float)), smooth(scale(b)), who) for (f, who, sz), a, b in zip(d["files"], d["P"]["old features"], d["P"]["new + normals + faults"])]
        for level in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            tell(f"{level} patients", score([i[:4] for i in items if i[4] != "nmt"], level))
            tell(f"{level} normals ", score([i[:4] for i in items if i[4] == "nmt"], level))
    else:
        level, new = float(sys.argv[2]), sys.argv[3]
        with ProcessPoolExecutor(4) as pool:
            T, N, Q = (list(pool.map(one, [(p, new) for p in sorted(Path(q).glob("*.pkl"))])) for q in sys.argv[4:7])
        for who in sorted({r[0][:4] for r in T}):
            tell("  " + who, score([r for r in T if r[0][:4] == who], level))
        tell("six patients", score(T, level))
        tell("normals", score(N, level))
        tell("Siena as 19 electrodes", score(Q, level))
