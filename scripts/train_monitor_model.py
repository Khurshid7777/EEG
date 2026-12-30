"""Increment 191: a new model for the seizure alarm of the monitor.

    python scripts/train_monitor_model.py cv FEATURES_DIR OUT.pkl          patients kept apart in 6 parts, four designs
    python scripts/train_monitor_model.py fit FEATURES_DIR DESIGN MODEL.json
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
LOUD, OLD = 1.3, 23
# columns used, normal records in training, copies with a spoiled electrode
DESIGNS = {"old features": (OLD, False, False), "old + normals": (OLD, True, False), "new + normals": (None, True, False), "new + normals + faults": (None, True, True)}


def spoil(d, rng):
    """A copy with faults of single electrodes: contact clicks, drift, the pulse under an electrode (about 25 an hour)."""
    d = {**d, **{k: d[k].copy() for k in ("epoch_rms", "epoch_band_conc", "epoch_domfreq", "epoch_rho")}, "epoch_relpow": {k: v.copy() for k, v in d["epoch_relpow"].items()}}
    n, ch = d["epoch_rms"].shape
    for _ in range(rng.poisson(25 * n / 3600)):
        c, a, long = rng.integers(ch), rng.integers(n), int(np.exp(rng.uniform(np.log(2), np.log(60))))
        s = slice(a, min(n, a + long))
        m = s.stop - s.start
        d["epoch_rms"][s, c] *= np.exp(rng.uniform(0.5, 2.5))
        slow = rng.random() < 0.8
        d["epoch_domfreq"][s, c] = rng.uniform(1, 3) if slow else rng.uniform(8, 30)
        d["epoch_band_conc"][s, c] = rng.uniform(0.4, 0.95, m)
        if rng.random() < 0.5:
            d["epoch_rho"][s, c] = rng.uniform(0.6, 0.97)
        share = dict(zip(("delta", "theta", "alpha", "beta", "gamma"), rng.dirichlet((12, 2, 1, .5, .3) if slow else (1, 1, 2, 5, 5))))
        for k, v in share.items():
            d["epoch_relpow"][k][s, c] = v
    return d


def rows(job):
    path, faults = job
    from neurolens.layer4_detect.ml_ictal import StreamingFeaturizerV6

    d = pickle.load(open(path, "rb"))
    if faults:
        d = spoil(d, np.random.default_rng(int.from_bytes(path.stem.encode()[-6:], "big") % 2**32))
    f = StreamingFeaturizerV6(LOUD)
    X = np.vstack([f.push(d["epoch_rms"][a:a + 600], d["epoch_band_conc"][a:a + 600], d["epoch_domfreq"][a:a + 600], {k: v[a:a + 600] for k, v in d["epoch_relpow"].items()}, d["epoch_rho"][a:a + 600])
                   for a in range(0, d["total"], 600)]).astype(np.float32)
    t = np.arange(len(X)) + 1.0
    y, keep = np.zeros(len(X), bool), np.ones(len(X), bool)
    for a, b in d["seizures"]:
        y |= (t >= a) & (t <= b)
        keep[((t >= a - 30) & (t < a)) | ((t > b) & (t <= b + 60))] = False
    return {"file": d["file"], "subject": d["subject"], "seizures": d["seizures"], "X": X, "y": y, "keep": keep}


def load(folder, faults=False):
    with ProcessPoolExecutor(4) as pool:
        return list(pool.map(rows, [(p, faults) for p in sorted(Path(folder).glob("*.pkl"))]))


def fit(parts, cols):
    from neurolens.evaluation.ml import fit_gbm

    return fit_gbm(np.vstack([r["X"][r["keep"]][:, :cols] for r in parts]), np.concatenate([r["y"][r["keep"]] for r in parts]))


def shift(m, level, to=0.7):
    """Moves the scale so that ``level`` becomes ``to``: the setting of the alarm (0.7) stays what it is."""
    logit = lambda q: float(np.log(q / (1 - q)))  # noqa: E731
    m.baseline += logit(to) - logit(level)
    m.meta["scale"] = f"{level} -> {to}"


def groups(R):
    """Six parts: patients by hours of recording, normal records evenly."""
    size, part, load_ = {}, {}, [0] * 6
    for r in R:
        if r["subject"] != "nmt":
            size[r["subject"]] = size.get(r["subject"], 0) + len(r["X"])
    for s in sorted(size, key=size.get, reverse=True):
        k = int(np.argmin(load_))
        part[s] = k
        load_[k] += size[s]
    normals = sorted(r["file"] for r in R if r["subject"] == "nmt")
    return [part.get(r["subject"], normals.index(r["file"]) % 6 if r["subject"] == "nmt" else 0) for r in R]


def smooth(p):
    from neurolens.layer4_detect.ml_ictal import SMOOTH_EPOCHS, _causal_mean

    return _causal_mean(p, SMOOTH_EPOCHS)


def events(items, level, run=5):
    """items: (file, seizures, smoothed probability). Seizures, found, median delay, other episodes, hours."""
    n = found = other = 0
    late, h = [], 0.0
    for _, sz, p in items:
        on = np.concatenate([[0], (p >= level).astype(int), [0]])
        a, b = np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]
        ok = b - a >= run
        t = [q for x, e in zip(a[ok] + run, b[ok]) for q in range(x, e + 1, 60)]                      # the alarm and its reminders
        near = lambda q: any(s - 30 <= q <= e + 60 for s, e in sz)  # noqa: E731
        for s, e in sz:
            hit = [q for q in t if s - 30 <= q <= e + 60]
            n, found = n + 1, found + bool(hit)
            if hit:
                late.append(min(hit) - s)
        last = -1e9
        for q in t:
            if not near(q):
                other += q - last > 95
                last = q
        h += len(p) / 3600
    return {"n": n, "found": found, "late": float(np.median(late)) if late else np.nan, "other": other, "h": h, "rate": other / max(h, 1e-9)}


def job_cv(a):
    k, name, train, cols, test = a
    m = fit(train, cols)
    return [(i, m.predict_proba(X[:, :cols])) for i, X in test]


def cv(folder, out):
    R = load(folder)
    F = load(folder, True)
    G = groups(R)
    pos = sum(int(r["y"].sum()) for r in R)
    print(len(R), "records,", len({r["subject"] for r in R}) - 1, "patients,", sum(len(r["seizures"]) for r in R), "seizures,", round(sum(len(r["X"]) for r in R) / 3600), "h,", pos, "seizure seconds", flush=True)
    P = {}
    for name, (cols, normals, faults) in DESIGNS.items():
        P[name] = [None] * len(R)
        for k in range(6):
            train = [r for r, g in zip(R, G) if g != k and (normals or r["subject"] != "nmt")]
            if faults:
                train += [r for i, (r, g) in enumerate(zip(F, G)) if g != k and (r["subject"] == "nmt" or i % 2 == 0)]
            for i, p in job_cv((k, name, train, cols, [(i, R[i]["X"]) for i, g in enumerate(G) if g == k])):
                P[name][i] = p.astype(np.float32)
        print(name, "done", flush=True)
        pickle.dump({"P": P, "files": [(r["file"], r["subject"], r["seizures"]) for r in R]}, open(out, "wb"))
    report(out)


def report(out):
    d = pickle.load(open(out, "rb"))
    ill = [i for i, f in enumerate(d["files"]) if f[1] != "nmt"]
    well = [i for i, f in enumerate(d["files"]) if f[1] == "nmt"]
    S = {name: [smooth(np.asarray(p, float)) for p in P] for name, P in d["P"].items()}
    take = lambda name, idx: [(d["files"][i][0], d["files"][i][2], S[name][i]) for i in idx]  # noqa: E731
    base = events(take("old features", ill), 0.7)
    print("old features at 0.7:", base["found"], "of", base["n"], f"others {base['rate']:.2f}/h, normals {events(take('old features', well), 0.7)['rate']:.2f}/h")
    for name in S:
        for goal in (base["found"], int(round(base["found"] * 0.95))):
            level = next((q for q in np.arange(0.99, 0.02, -0.01) if events(take(name, ill), q)["found"] >= goal), None)
            if level is None:
                print(name, "never finds", goal)
                continue
            e, w = events(take(name, ill), level), events(take(name, well), level)
            print(f"{name:24s} at {level:.2f}: found {e['found']} of {e['n']}, delay {e['late']:.0f} s, others {e['rate']:.2f}/h; normals {w['rate']:.2f}/h")


if __name__ == "__main__":
    if sys.argv[1] == "cv":
        cv(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        cols, normals, faults = DESIGNS[sys.argv[3]]
        R = [r for r in load(sys.argv[2]) if normals or r["subject"] != "nmt"]
        if faults:
            R += [r for i, r in enumerate(load(sys.argv[2], True)) if r["subject"] == "nmt" or i % 2 == 0]
        m = fit(R, cols)
        m.meta.update(name=Path(sys.argv[4]).stem, design=sys.argv[3], training_patients=len({r["subject"] for r in R}) - normals)
        shift(m, 0.72)                                  # level chosen in cross-validation
        m.save(sys.argv[4])
