"""Increment 163: heart rate next to the EEG (docs/preregistration_increment163.md). `main` is the first run (version 1 of the method, commit
e72948f); `second` is the check of version 2 on two new sets, with the marks of the first run kept by `keep`;
`live` (increment 165) compares the live page with the whole recording.

    PYTHONPATH=src python scripts/assess_heart_rate.py <siena> <mitdb> <szdb> <docs/increment163_assess.json>
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import ecg_sets  # noqa: E402
from ecg_sets import mitdb, szdb, szdb_ecg  # noqa: E402

PIECE_S, FAR_S, EVERY_S, USUAL_S = 1800.0, 600.0, 300.0, 60.0
TOLERANCE_S, CLOSE_BPM = .15, 5.0


def near(a, b):
    """For every time in a: is there one in b within the tolerance?"""
    if not len(b):
        return np.zeros(len(a), bool)
    j = np.searchsorted(b, a).clip(1, max(1, len(b) - 1))
    return np.minimum(np.abs(a - b[j - 1]), np.abs(a - b[np.minimum(j, len(b) - 1)])) <= TOLERANCE_S


def accuracy(item):
    from neurolens.layer3_features import heart_rate as H

    root, name = item
    x, fs, true, flutter = mitdb(root, name)
    tr, found, err, n = H.rate(x, fs), H.beats(x, fs), [], 0
    away = lambda t: not any(a - 5 < t < b + 5 for a, b in flutter)  # noqa: E731
    for t, v in zip(tr["t"], tr["bpm"]):
        here = true[(true >= t - 5) & (true < t + 5)]
        if len(here) < 4 or not away(t):
            continue
        n += 1
        if np.isfinite(v):
            err.append(abs(v - 60 / float(np.median(np.diff(here)))))
    return {"record": name, "stretches": n, "readable": len(err), "close": int(np.sum(np.asarray(err) <= CLOSE_BPM)),
            "found": round(float(near(true, found).mean()), 4), "right": round(float(near(found, true).mean()), 4)}


def counted(item):
    """Version 2: the true rate is counted from the beats of the experts in the same way."""
    from neurolens.layer3_features import heart_rate as H

    root, name, kind = item
    x, fs, true, flutter = getattr(ecg_sets, kind)(root, name)
    tr, err, n = H.rate(x, fs), [], 0
    for t, v in zip(tr["t"], tr["bpm"]):
        here = true[(true >= t - 5) & (true < t + 5)]
        if len(here) < 4 or any(a - 5 < t < b + 5 for a, b in flutter):
            continue
        n += 1
        if np.isfinite(v):
            err.append(abs(v - 60 * (len(here) - 1) / (here[-1] - here[0])))
    return {"record": name, "stretches": n, "readable": len(err), "close": int(np.sum(np.asarray(err) <= CLOSE_BPM))}


def moments(track, sz, end):
    """Seizures and ordinary moments (every 5 minutes, at least 10 minutes from a seizure)."""
    from neurolens.layer3_features import heart_rate as H

    far = [t for t in np.arange(150, end - 200, EVERY_S) if all(t + USUAL_S < a - FAR_S or t > b + FAR_S for a, b in sz)]
    return {"seizures": [H.rise(track, a, b) | {"start": round(a), "length": round(b - a)} for a, b in sz],
            "ordinary": [H.rise(track, t, t + USUAL_S)["state"] for t in far]}


def boston(item):
    from neurolens.layer3_features import heart_rate as H

    root, name = item
    x, fs = szdb_ecg(root, name)
    return {"patient": name, "set": "szdb", **moments(H.rate(x, fs), szdb(root)[name], len(x) / fs)}


_DET = {}


def marks_of(sig):
    """Marks of the seizure detector of the program (offline model and working point of configs/ml.yaml)."""
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference
    from neurolens.layer3_features.feature_set import compute_features
    from neurolens.pipeline import Pipeline

    if not _DET:
        _DET["p"] = Pipeline(provider_pref="deterministic")
    p = _DET["p"]
    analysis = rereference(apply_filters(sig, p.cfg.filters), "average")
    f = compute_features(analysis, p.cfg.filters, rhythm=bool(getattr(p._ml_detector, "needs_rhythm", False) or getattr(p._ml_detector.model, "needs_rhythm", False)))
    return [(float(e.t_start), float(e.t_end)) for e in p._ml_detector.detect(analysis, f, p.cfg.thresholds)]


def siena(item):
    from assess_periodic_longterm import AGES  # noqa: F401 - ages are needed by piece()
    from assess_periodic_longterm import piece, plain, seizures

    path, t0, t1 = item
    try:
        s = piece(path, t0, t1)
        ecg = next((i for i, c in enumerate(s.channel_names) if c.upper() in ("ECG", "EKG")), None)
        from scipy.signal import resample_poly

        out = {"file": path.name, "patient": path.parent.name, "t0": t0, "marks": [(a + t0, b + t0) for a, b in marks_of(s)],
               "sz": seizures(path.parent.parent).get(plain(path.name), [])}
        out["ecg"] = None if ecg is None else resample_poly(s.signal[ecg].astype(np.float32), 25, 64).astype(np.float32)
        return out if s.sampling_rate_hz == 512 else {**out, "error": f"{s.sampling_rate_hz} Hz"}
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return {"file": path.name, "patient": path.parent.name, "t0": t0, "error": f"{type(exc).__name__}: {exc}"}


def share(rows, seed=0, n=4000):
    """Share of True with a 95% interval; patients are drawn, not single moments. rows: [(patient, bool)]."""
    if not rows:
        return {"n": 0}
    by = {}
    for p, v in rows:
        by.setdefault(p, []).append(bool(v))
    k, m = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
    pick = np.random.default_rng(seed).integers(0, len(k), (n, len(k)))
    q = np.percentile(k[pick].sum(1) / m[pick].sum(1), [2.5, 97.5])
    return {"n": int(m.sum()), "yes": int(k.sum()), "patients": len(by), "share": round(float(k.sum() / m.sum()), 3), "ci95": [round(float(v), 3) for v in q]}


def ratio(true, false, seed=0, n=4000):
    """How many times more often the rate rises at true marks than at false ones, with a 95% interval over patients."""
    names = sorted({p for p, _ in true + false})
    c = {p: [sum(v for q, v in r if q == p) if i == 0 else sum(q == p for q, _ in r) for r in (true, false) for i in (0, 1)] for p in names}
    a = np.array([c[p] for p in names], float)

    def lr(s):
        return ((s[..., 0] + .5) / (s[..., 1] + 1)) / ((s[..., 2] + .5) / (s[..., 3] + 1))
    pick = np.random.default_rng(seed).integers(0, len(names), (n, len(names)))
    q = np.percentile(lr(a[pick].sum(1)), [2.5, 97.5])
    return {"ratio": round(float(lr(a.sum(0))), 2), "ci95": [round(float(v), 2) for v in q]}


def keep(argv):
    """<siena> <folder>: the ECG at 200 Hz and the seizure marks of the test recordings, read again by `second`."""
    from assess_periodic_monitor import length

    root, dst = Path(argv[0]), Path(argv[1])
    dst.mkdir(exist_ok=True)
    work = [(f, t, min(t + PIECE_S, n)) for f in sorted(root.glob("PN*/*.edf")) if f.parent.name not in ("PN16", "PN17")
            for n in [length(f)] for t in np.arange(0, n - 60, PIECE_S)]
    parts = {}
    with Pool(3) as pool:
        for r in pool.imap_unordered(siena, work):
            if "error" in r:
                raise SystemExit(f"{r['file']}: {r['error']}")
            parts.setdefault(r["file"], []).append(r)
    for name, rs in parts.items():
        rs.sort(key=lambda r: r["t0"])
        np.save(dst / f"{name}.npy", np.concatenate([r["ecg"] for r in rs]))
        (dst / f"{name}.json").write_text(json.dumps({"patient": rs[0]["patient"], "sz": rs[0]["sz"], "marks": [m for r in rs for m in r["marks"]]}))


def second(argv):
    """<incartdb> <edb> <szdb> <kept Siena ECG and marks> <docs/increment163_assess2.json>"""
    from neurolens.layer3_features import heart_rate as H

    inc, eur, bos, kept, dst = map(Path, argv)
    res = {}
    with Pool(4) as pool:
        for kind, root in (("incartdb", inc), ("edb", eur)):
            r = pool.map(counted, [(root, n, kind) for n in (root / "RECORDS").read_text().split()], chunksize=1)
            n, ok, close = (sum(q[k] for q in r) for k in ("stretches", "readable", "close"))
            res[kind] = {"records": len(r), "stretches": n, "readable": round(ok / n, 4), "close": round(close / ok, 4), "each": r}
        people = pool.map(boston, [(bos, n) for n in sorted(szdb(bos))])
    marks = {True: [], False: []}
    for f in sorted(kept.glob("*.npy")):
        d, x = json.loads(f.with_suffix(".json").read_text()), np.load(f)
        tr = H.rate(x, 200.0)
        people.append({"patient": d["patient"], "set": "siena", **moments(tr, d["sz"], len(x) / 200)})
        for a, b in d["marks"]:
            hit = any(a < e + 10 and b > s - 10 for s, e in d["sz"])
            if hit or all(b < s - FAR_S or a > e + FAR_S for s, e in d["sz"]):
                marks[hit].append((d["patient"], H.rise(tr, a, b)["state"]))
    res |= told(people, marks)
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: ({a: b for a, b in v.items() if a != "each"} if isinstance(v, dict) else v) for k, v in res.items() if k != "seizures"}, ensure_ascii=False))


BUFFER_S = 1800.0                     # memory of the live page


def as_live(item):
    """Increment 165: what the live page says, from the last 30 minutes only, against the count over the whole recording."""
    from neurolens.layer3_features import heart_rate as H

    who, x, sz, marks, seed = item
    whole, n, rng = H.rate(x, 200.0), len(x) / 200, np.random.default_rng(seed)

    def seen(end):                                        # the buffer that ends at this moment, on its own clock
        a = max(0.0, end - BUFFER_S)
        return a, H.rate(x[int(a * 200):int(end * 200)], 200.0)

    now = []
    for end in rng.choice(np.arange(60, n, 5.0), min(60, int(n / 5) - 12), replace=False):
        true = whole["bpm"][np.argmin(abs(whole["t"] - (end - 5)))]
        now.append((float(seen(end)[1]["bpm"][-1]), float(true)))
    final, waits = [], []
    for a, b, kind in [(a, b, "mark") for a, b in marks] + [(a, b, "seizure") for a, b in sz]:
        if min(b + 60, a + 180) + 5 > n:
            continue
        told = H.at_alarms(whole, [(a, b)])[0]["state"]
        for late in (0, 10, 20, 30, 40, 50, 65):
            end = 5 * np.ceil((b + late) / 5)
            t0, tr = seen(end)
            state = H.at_alarms(tr, [(a - t0, b - t0)], end - t0)[0]["state"]
            if state == "rise" and told == "rise":
                waits.append(late)
            if state != "pending":
                break
        final.append((kind, told, state))
    again = []                                            # a reminder every minute of a long seizure
    for a, b in sz:
        alarms = [(t, t + 30.0) for t in np.arange(a, b, 60.0)]
        r = [q["state"] for q in H.at_alarms(whole, alarms)]
        if b - a > 60 and r[0] == "rise":
            again += [(q, H.rise(whole, *k)["state"]) for q, k in zip(r[1:], alarms[1:])]
    far = [t for t in np.arange(150 + 600, n - 200, EVERY_S) if all(t + USUAL_S < a - FAR_S or t - 600 > b + FAR_S for a, b in sz)]
    return {"patient": who, "now": now, "final": final, "waits": waits, "again": again, "old": [H.rise(whole, t, t + USUAL_S, t - 600)["state"] for t in far]}


def live(argv):
    """<szdb or -> <kept Siena ECG and marks> <docs/increment165_assess.json>"""
    bos, kept, dst = argv
    items = []
    for i, f in enumerate(sorted(Path(kept).glob("*.npy"))):
        d = json.loads(f.with_suffix(".json").read_text())
        items.append((d["patient"], np.load(f), [tuple(v) for v in d["sz"]], [tuple(v) for v in d["marks"]], i))
    if bos != "-":
        from neurolens.layer3_features.heart_rate import _at_200

        for i, name in enumerate(sorted(szdb(Path(bos)))):
            x, fs = szdb_ecg(Path(bos), name)
            items.append((name, _at_200(x, fs), [tuple(v) for v in szdb(Path(bos))[name]], [], 100 + i))
    with Pool(4) as pool:
        rs = pool.map(as_live, items, chunksize=1)
    pairs = np.array([p for r in rs for p in r["now"]])
    shown, true = np.isfinite(pairs[:, 0]), np.isfinite(pairs[:, 1])
    final, again, old = ([(r["patient"], v) for r in rs for v in r[k]] for k in ("final", "again", "old"))
    waits = [w for r in rs for w in r["waits"]]
    res = {"files": len(items), "L1": {"moments": len(pairs), "shown": int(shown.sum()), "right": round(float((abs(pairs[shown, 0] - pairs[shown, 1]) <= CLOSE_BPM).mean()), 4),
                                       "shown_of_readable": round(float(shown[true].mean()), 4)},
           "L2": {k: share([(p, a == b) for p, (kind, a, b) in final if kind == k]) for k in ("mark", "seizure")},
           "L2_changed": [[p, *v] for p, v in final if v[1] != v[2]],
           "L3": {"reminders": len(again), "rise": sum(a == "rise" for _, (a, _) in again), "rise_without_the_rule": sum(b == "rise" for _, (_, b) in again)},
           "L4": share([(p, s == "rise") for p, s in old if s != "unreadable"]),
           "rise_seen_s_after_the_end_of_the_mark": {str(k): waits.count(k) for k in sorted(set(waits))}}
    Path(dst).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


def told(people, marks):
    judged = lambda rows: [(p, s == "rise") for p, s in rows if s != "unreadable"]  # noqa: E731
    seiz, usual = [(p["patient"], s["state"]) for p in people for s in p["seizures"]], [(p["patient"], s) for p in people for s in p["ordinary"]]
    return {"E2_ordinary": share(judged(usual)), "E3_seizures": share(judged(seiz)),
            "readable_seizures": share([(p, s != "unreadable") for p, s in seiz]), "readable_ordinary": share([(p, s != "unreadable") for p, s in usual]),
            "E4": {"at_true": share(judged(marks[True])), "at_false": share(judged(marks[False])), **ratio(judged(marks[True]), judged(marks[False])),
                   "unreadable": {str(k): sum(s == "unreadable" for _, s in v) for k, v in marks.items()}},
            "seizures": [{"patient": p["patient"], **s} for p in people for s in p["seizures"]]}


def main(argv):
    from neurolens.layer3_features import heart_rate as H

    from assess_periodic_monitor import length

    root, mit, bos, dst = Path(argv[0]), Path(argv[1]), Path(argv[2]), Path(argv[3])
    names = [r for r in (mit / "RECORDS").read_text().split() if r.startswith("2")]
    files = [(f, length(f)) for f in sorted(root.glob("PN*/*.edf"))]
    work = [(f, t, min(t + PIECE_S, n)) for f, n in files for t in np.arange(0, n - 60, PIECE_S)]
    with Pool(4) as pool:
        acc = pool.map(accuracy, [(mit, n) for n in names])
        people = pool.map(boston, [(bos, n) for n in sorted(szdb(bos))])
        parts = {}
        for r in pool.imap_unordered(siena, work):
            parts.setdefault(r["file"], []).append(r)
    errors, marks, no_ecg = [], {True: [], False: []}, []
    for name, rs in sorted(parts.items()):
        rs.sort(key=lambda r: r["t0"])
        errors += [{k: r.get(k) for k in ("file", "t0", "error")} for r in rs if "error" in r]
        if any("error" in r for r in rs):
            continue
        if any(r["ecg"] is None for r in rs):
            no_ecg.append(name)
            continue
        x = np.concatenate([r["ecg"] for r in rs])
        tr, sz, who = H.rate(x, 200.0), rs[0]["sz"], rs[0]["patient"]
        people.append({"patient": who, "file": name, "set": "siena", "readable": round(float(np.isfinite(tr["bpm"]).mean()), 3),
                       **moments(tr, sz, len(x) / 200)})
        for a, b in (m for r in rs for m in r["marks"]):
            hit = any(a < e + 10 and b > s - 10 for s, e in sz)
            if hit or all(b < s - FAR_S or a > e + FAR_S for s, e in sz):
                marks[hit].append((who, H.rise(tr, a, b)["state"]))
    n, ok, close = (sum(r[k] for r in acc) for k in ("stretches", "readable", "close"))
    judged = lambda rows: [(p, s == "rise") for p, s in rows if s != "unreadable"]  # noqa: E731
    seiz = [(p["patient"], s["state"]) for p in people for s in p["seizures"]]
    usual = [(p["patient"], s) for p in people for s in p["ordinary"]]
    res = {"errors": errors, "no_ecg": no_ecg,
           "E1": {"readable": round(ok / n, 4), "close": round(close / ok, 4), "stretches": n, "records": acc},
           "E2_ordinary": share(judged(usual)), "E3_seizures": share(judged(seiz)),
           "readable_seizures": share([(p, s != "unreadable") for p, s in seiz]), "readable_ordinary": share([(p, s != "unreadable") for p, s in usual]),
           "E4": {"at_true": share(judged(marks[True])), "at_false": share(judged(marks[False])), **ratio(judged(marks[True]), judged(marks[False])),
                  "unreadable": {str(k): sum(s == "unreadable" for _, s in v) for k, v in marks.items()}},
           "by_set": {k: {"seizures": share(judged([(p["patient"], s["state"]) for p in people if p["set"] == k for s in p["seizures"]])),
                          "ordinary": share(judged([(p["patient"], s) for p in people if p["set"] == k for s in p["ordinary"]]))} for k in ("szdb", "siena")},
           "seizures": [{"patient": p["patient"], **s} for p in people for s in p["seizures"]]}
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("seizures", "E1")}, ensure_ascii=False, indent=1), res["E1"]["readable"], res["E1"]["close"])


if __name__ == "__main__":
    {"keep": keep, "second": second, "live": live}.get(sys.argv[1], lambda _: main(sys.argv[1:]))(sys.argv[2:])
