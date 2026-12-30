"""Increment 188: a loud beginning in the monitor (docs/preregistration_increment188.md).

    python scripts/assess_loud_monitor.py main  UNSEEN_DIR TRAINED_DIR LOUD_NORMALS_DIR OTHER_NORMALS_DIR
    python scripts/assess_loud_monitor.py check UNSEEN_DIR WORK_DIR          the whole monitor on 8 pieces against the replay
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
LOUD, GAINS, STEP = 1.3, (1, 1.5, 2, 3), 5


@lru_cache
def setup():
    from neurolens.layer4_detect.ml_ictal import load_model
    from neurolens.realtime.monitor import RealtimeMonitor

    mon = RealtimeMonitor()
    mode = mon.cfg.ml.realtime
    return load_model(mon.cfg.ml_model_path(mode.model)), mode, mon._rt


class Ready:
    """The model's answers for the whole stream, worked out in one pass and handed out in portions (same numbers, much faster)."""
    def __init__(self, model, d, rule, start):
        from neurolens.layer4_detect.ml_ictal import StreamingFeaturizer

        X = StreamingFeaturizer(LOUD if rule else None).push(d["epoch_rms"][start:], d["epoch_band_conc"][start:], d["epoch_domfreq"][start:], {k: v[start:] for k, v in d["epoch_relpow"].items()})
        self.p, self.i = model.predict_proba(X), 0

    def predict_proba(self, X):
        self.i += len(X)
        return self.p[self.i - len(X):self.i]


def alarms(d, rule, start=0, fast=True):
    """Times of the seizure alarms of the monitor's own detector and alarm manager."""
    from neurolens.contracts.alarms import AlarmSeverity, AlarmType
    from neurolens.evaluation.realtime_replay import _MSG
    from neurolens.realtime.alarms import AlarmCandidate, AlarmManager
    from neurolens.realtime.ml_stream import StreamingIctalML

    model, mode, rt = setup()
    det, mgr, out = StreamingIctalML(Ready(model, d, rule, start) if fast else model, mode.threshold, mode.min_epochs, record=False, loud_start=LOUD if rule else None), AlarmManager(rt), []
    n = len(d["epoch_rms"])
    for i, b in enumerate(range(start + 30, n + 1, STEP)):              # the first window is 30 s long, then a new one every 5 s
        a = start if i == 0 else b - STEP
        f = SimpleNamespace(epoch_times=np.arange(a, b, dtype=float), eeg_channels=[], epoch_relpow={k: v[a:b] for k, v in d["epoch_relpow"].items()}, **{k: d[k][a:b] for k in ("epoch_rms", "epoch_band_conc", "epoch_domfreq")})
        c = [AlarmCandidate(type=AlarmType.SEIZURE, severity=AlarmSeverity.CRITICAL, message=_MSG, confidence=e.confidence, is_critical=True) for e in det.update(0.0, f)]
        out += [b for _ in mgr.process(c, i, float(b - 30), float(b), 0.0)]
    return out


def piece(path):
    d = pickle.load(open(path, "rb"))
    a, b = d["sz"]
    out = {"file": d["file"], "lead": d["lead"]}
    for g in GAINS:
        x = {**d, "epoch_rms": d["epoch_rms"].copy()}
        x["epoch_rms"][:25] *= g
        out[g] = []
        for rule in (False, True):
            t = alarms(x, rule)
            hit = [q for q in t if a - 30 <= q <= b + 60]
            out[g].append((min(hit) - a if hit else None, len([q for q in t if not a - 30 <= q <= b + 60])))
    return out


def normal(path):
    d = pickle.load(open(path, "rb"))
    if "f" in d:
        f = d["f"]
        d = {**{k: np.asarray(getattr(f, k), float) for k in ("epoch_rms", "epoch_band_conc", "epoch_domfreq")}, "epoch_relpow": {k: np.asarray(v, float) for k, v in f.epoch_relpow.items()}}
    n = len(d["epoch_rms"])
    return {"now": len(alarms(d, False)), "M": len(alarms(d, True)), "after the noise": len(alarms(d, False, 60)), "h": n / 3600, "h2": (n - 60) / 3600}


def main(unseen, trained, loud, other):
    with ProcessPoolExecutor(4) as pool:
        A, B = (list(pool.map(piece, sorted(Path(p).glob("*.pkl")))) for p in (unseen, trained))
        N = list(pool.map(normal, sorted(Path(loud).glob("*.pkl"))))
        Q = list(pool.map(normal, [p for p in sorted(Path(other).glob("*.pkl")) if "abnormal" not in p.name]))
    found = lambda rows, g, i: sum(r[g][i][0] is not None for r in rows)  # noqa: E731
    for name, rows in (("not trained on", A), ("trained on", B), ("all", A + B)):
        print(f"{name}: {len(rows)} pieces")
        for g in GAINS:
            lat = [np.median([r[g][i][0] for r in rows if r[g][i][0] is not None] or [np.nan]) for i in (0, 1)]
            print(f"   x{g}: found now {found(rows, g, 0)}, M {found(rows, g, 1)}; median delay {lat[0]:.0f} / {lat[1]:.0f} s; other alarms {sum(r[g][0][1] for r in rows)} / {sum(r[g][1][1] for r in rows)}")
    R = A + B
    pct = lambda rows, gs, i: 100 * sum(found(rows, g, i) for g in gs) / (len(rows) * len(gs))  # noqa: E731
    print(f"M0: lost at x2 and x3 {pct(R, (1,), 0) - pct(R, (2, 3), 0):.1f} points (needs 10)")
    print(f"M1: gain all {pct(R, GAINS[1:], 1) - pct(R, GAINS[1:], 0):+.1f} (needs 10), not trained on {pct(A, GAINS[1:], 1) - pct(A, GAINS[1:], 0):+.1f} (needs 5)")
    print(f"M2: even beginning {found(R, 1, 0)} -> {found(R, 1, 1)}")
    for name, v in (("loud normals", N), ("other normals", Q)):
        h, h2 = sum(r["h"] for r in v), sum(r["h2"] for r in v)
        print(f"{name}: {len(v)} records, {h:.1f} h; alarms per hour now {sum(r['now'] for r in v) / h:.2f}, M {sum(r['M'] for r in v) / h:.2f}, switched on after the noise {sum(r['after the noise'] for r in v) / h2:.2f}; records with an alarm {sum(r['now'] > 0 for r in v)} / {sum(r['M'] > 0 for r in v)} / {sum(r['after the noise'] > 0 for r in v)}")
    h, h2 = sum(r["h"] for r in N), sum(r["h2"] for r in N)
    print(f"M3: ratio {(sum(r['M'] for r in N) / h) / max(1e-9, sum(r['after the noise'] for r in N) / h2):.2f} (at most 1.2)")


def whole(job):
    from assess_review_queue import cut
    from neurolens.realtime.monitor import RealtimeMonitor
    from neurolens.realtime.stream import EdfReplaySource

    path, src, work, gain = job
    d = pickle.load(open(path, "rb"))
    onset = int(path.stem.split("_")[-2])
    edf = work / (path.stem + ".edf")
    cut(src, onset - d["lead"], edf, gain)
    res = []
    for rule in (False, True):
        mon = RealtimeMonitor()
        mon._ml._feat.loud_start = LOUD if rule else None
        s = mon.run(EdfReplaySource(edf, chunk_s=mon.cfg.realtime.step_s))
        res.append([round(a.t_end) for a in s.alarms if a.type.value == "seizure"])
    edf.unlink()
    x = {**d, "epoch_rms": d["epoch_rms"].copy()}
    x["epoch_rms"][:25] *= gain
    return path.stem, d["sz"], res, [alarms(x, r) for r in (False, True)]


def check(unseen, work):
    base = ROOT / "data/physionet"
    files = [p for p in sorted(Path(unseen).glob("*.pkl")) if p.stem.endswith("_120")][::3][:8]
    where = {f.stem: f for f in base.rglob("*.edf")}
    Path(work).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(whole, [(p, where["_".join(p.stem.split("_")[:-2])], Path(work), 3) for p in files]):
            print(r[0], "seizure", [round(q) for q in r[1]], "| whole monitor now/M", r[2], "| replay now/M", r[3], flush=True)


if __name__ == "__main__":
    {"main": main, "check": check}[sys.argv[1]](*sys.argv[2:])
