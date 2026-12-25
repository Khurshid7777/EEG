"""Increment 161: periodic discharges in the streaming monitor (docs/preregistration_increment161.md).

    PYTHONPATH=src:scripts python scripts/assess_periodic_monitor.py replay DIR [PART/PARTS] ROOT             # recordings as a stream
    PYTHONPATH=src:scripts python scripts/assess_periodic_monitor.py imitation DIR [PART/PARTS] ROOT LIB.npz  # trains put into them
    PYTHONPATH=src:scripts python scripts/assess_periodic_monitor.py summary DIR OUT.json ROOT [marks of increment 157, jsonl]

ROOT: the Siena files of the patients to read (PNxx/PNxx-n.edf and Seizures-list). Runs can be repeated: what is in DIR is kept.
Compared are the alarms a physician would get: the new search with its rules, and the first detector in windows of 30 s every 5 s with
the rule "iic". Both read the same samples through the filters of the monitor.
"""
import json
import os
import re
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

from assess_periodic_longterm import near, of_file, piece, rate, seizures  # noqa: E402
from assess_periodic_shape import KINDS, VISIBLE, setup, share  # noqa: E402

SEED, BLOCK_S, PIECE_S = 161, 300.0, 1200.0
N_PIECES, N_VARIANTS = 4, 2
LASTING_FROM_S = 480.0                                          # a train that starts under monitoring and goes on to the end
LATE_S, WHOLE_S = 120, 360                                      # an alarm counts within 2 min of its onset; within 6 min of the start of the monitor


def length(path):
    import pyedflib

    r = pyedflib.EdfReader(str(path))
    try:
        return float(r.getFileDuration())
    finally:
        r.close()


class Alarms:
    """AlarmManager fed with the marks of one detector; time stands for the end of what has been received."""

    def __init__(self, cfg):
        from neurolens.realtime.alarms import AlarmManager

        self.mgr, self.out, self.k = AlarmManager(cfg.realtime), [], 0

    def step(self, now, candidates):
        for a in self.mgr.process(candidates, self.k, now, now, 0.0):
            self.out.append({"type": a.type.value, "at": round(now, 1), "t0": a.t_start, "t1": a.t_end, "conf": a.confidence})
        self.k += 1


def stream(blocks, names, fs, age, ecg=True, old=True):
    """blocks: iterable of (t0, samples) -> alarms and patterns of the new search and alarms of the first detector."""
    from neurolens.contracts.alarms import AlarmSeverity, AlarmType
    from neurolens.contracts.report import Bilingual
    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference
    from neurolens.layer4_detect.periodic import PeriodicPatternDetector
    from neurolens.realtime.alarms import AlarmCandidate
    from neurolens.realtime.monitor import _periodic_candidate
    from neurolens.realtime.periodic_stream import StreamingPeriodic

    cfg, model = setup()
    p = PatientInfo(age_years=age)
    use = [i for i, n in enumerate(names) if ecg or n.upper() not in ("ECG", "EKG")]
    s = StreamingPeriodic(model, cfg.thresholds, cfg.filters, [names[i] for i in use], fs, p)
    new, first = Alarms(cfg), Alarms(cfg)
    thr = cfg.thresholds.model_copy(update=dict(cfg.realtime.threshold_overrides))
    detector, none = PeriodicPatternDetector(), Bilingual(ru="", uz="")

    class NoFeatures:
        channel_summary = {}

    kept, marks = None, []
    step, win = int(5 * fs), int(30 * fs)
    for t0, x in blocks:
        for a in range(0, x.shape[1], step):                    # chunks of 5 s, as the monitor gets them
            now = t0 + min(a + step, x.shape[1]) / fs
            ev = s.push(x[use, a:a + step])
            marks += [{"at": round(now, 1), "t0": e.t_start, "t1": e.t_end, "hz": e.acns.frequency_hz, "side": e.localization.lateralization,
                       "doubt": e.metadata.get("periodic_doubt"), "score": e.evidence[2].value} for e in ev]
            new.step(now, [c for c in map(_periodic_candidate, ev) if c])
            if old:
                kept = x[:, a:a + step] if kept is None else np.concatenate([kept, x[:, a:a + step]], axis=1)[:, -win:]
                if kept.shape[1] == win:
                    w = rereference(apply_filters(UnifiedSignal(signal=kept, sampling_rate_hz=fs, channel_names=names, patient=p), cfg.filters), "average")
                    first.step(now, [AlarmCandidate(AlarmType.IIC, AlarmSeverity.WARNING, none, e.confidence, span=(now - 30 + e.t_start, now - 30 + e.t_end))
                                     for e in detector._periodic_discharges(w, NoFeatures, thr, None)
                                     if e.acns.iic and e.confidence >= thr.detection_min_confidence])
    return {"alarms": new.out, "marks": marks, "searched_s": s.searched_s, "qrs": len(s.qrs),
            "patterns": [{"t0": e.t_start, "t1": e.t_end, "hz": e.acns.frequency_hz, "side": e.localization.lateralization,
                          "doubt": e.metadata.get("periodic_doubt"), "score": e.evidence[2].value} for e in s.patterns()],
            **({"old": first.out} if old else {})}


def replay(item):
    from assess_periodic_longterm import AGES

    path, ecg, limit = item
    base = {"file": path.name, "patient": path.parent.name, "ecg": ecg}
    try:
        n = min(length(path), limit or 1e9)
        head = piece(path, 0, 1)
        blocks = ((t, piece(path, t, min(t + BLOCK_S, n)).signal) for t in np.arange(0, n - 1, BLOCK_S))
        return {**base, "seconds": n, "has_ecg": any(c.upper() in ("ECG", "EKG") for c in head.channel_names),
                **stream(blocks, head.channel_names, head.sampling_rate_hz, AGES[path.parent.name], ecg, old=ecg)}
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


def with_trains(sig, trains):
    """Raw recording with trains (19 channels in the order of the detector, 128 Hz) added to its electrodes."""
    from fractions import Fraction

    from neurolens.layer4_detect import periodic_discharges as shapes
    from scipy.signal import resample_poly

    q = Fraction(int(round(sig.sampling_rate_hz)), int(shapes.FS))
    add = resample_poly(trains, q.numerator, q.denominator, axis=1)
    x, up = sig.signal.astype(np.float64).copy(), [c.upper() for c in sig.channel_names]
    m = min(x.shape[1], add.shape[1])
    x[[up.index(c) for c in shapes.CHANNELS], :m] += add[:, :m]
    return x.astype(np.float32)


def imitation(item):
    """One piece of 20 min: short trains (as in increment 157), a train that starts in the 9th minute and stays, one that is there from the start."""
    from assess_periodic_longterm import AGES, prepared
    from neurolens.layer4_detect import periodic_discharges as shapes
    from periodic_imitations import insert, lasting

    path, t0, variant, lib = item
    base = {"file": path.name, "patient": path.parent.name, "piece": t0, "variant": variant}
    try:
        age, dur = AGES[path.parent.name], length(path)
        raw = piece(path, t0, t0 + PIECE_S)
        clean, _ = prepared(path, t0, t0 + PIECE_S, dur)
        x = shapes.prepare(clean)
        rng = np.random.default_rng([SEED, zlib.crc32(path.name.encode()), int(t0), variant])
        with np.load(lib) as z:
            library = {k: z[k] for k in z.files}
        _, trains, alone = insert(x, rng, library, KINDS)
        go = lambda y, ecg, s=PIECE_S: stream([(0.0, with_trains(raw, y)[:, :int(s * raw.sampling_rate_hz)])], raw.channel_names, raw.sampling_rate_hz, age, ecg, old=ecg)  # noqa: E731
        slim = lambda r: {k: r[k] for k in ("alarms", "marks", "old") if k in r}  # noqa: E731
        out = {**base, "has_ecg": any(c.upper() in ("ECG", "EKG") for c in raw.channel_names), "trains": trains, "short": slim(go(sum(alone), True))}
        one, t = lasting(x, rng, library, .95 * PIECE_S, .75, 2.3)
        times = np.asarray(t.pop("times"))
        out["lasting"] = {k: v for k, v in t.items() if isinstance(v, (int, float, str))}
        out["start_s"] = float(times[times >= LASTING_FROM_S + rng.uniform(0, 60)][0])      # at any second of the minute
        late = one.copy()
        late[:, :int((out["start_s"] - .3) * shapes.FS)] = 0
        for name, y, s in (("late", late, out["start_s"] + LATE_S + 5), ("whole", one, WHOLE_S + 5)):       # what comes later does not count
            for ecg in (True, False):
                out[f"{name}_{'ecg' if ecg else 'no_ecg'}"] = slim(go(y, ecg, s))
        return out
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


RED = ("periodic_discharges", "periodic_fast")


def told(r, t0, within, types=RED, key="alarms"):
    """Seconds from ``t0`` to the first alarm of these types about something after it, or None when it takes longer than ``within``."""
    d = [a["at"] - t0 for a in r[key] if a["type"] in types and a["t1"] > t0 and 0 <= a["at"] - t0 <= within]
    return min(d) if d else None


def marked(r, t, key="marks"):
    """Is a train marked? For the first detector the alarm stands for the mark: it has no other output in the monitor."""
    from periodic_imitations import overlaps

    return any(overlaps(e["t0"], e["t1"], t) for e in r[key] if key == "old" or e["doubt"] is None)


def offline(root, folder):
    """Red marks per hour of the same recordings read as a whole, from increment 157 (``assess_periodic_longterm.py marks``)."""
    from neurolens.layer4_detect.periodic_discharges import merge_chains

    _, model = setup()
    rows, sz, k, h = [json.loads(s) for s in Path(folder).read_text().splitlines()], seizures(root), {}, {}
    for f in {r["file"] for r in rows if "chains" in r}:
        rr = [r for r in rows if r["file"] == f]
        q = rr[0]["patient"]
        h[q] = h.get(q, 0) + max(r["t1"] for r in rr) / 3600
        found = [c for r in rr for c in r["chains"] if c["score"] >= model.meta["review_threshold"]]
        k[q] = k.get(q, 0) + sum(e["score"] >= model.meta["critical_threshold"] and not near(e, of_file(f, sz) or []) for e in (merge_chains(found) if found else []))
    return rate(k, h)


def summary(folder, dst, root, before=None):
    rd = lambda n: [json.loads(s) for s in (folder / n).read_text().splitlines()] if (folder / n).exists() else []  # noqa: E731
    sz, rows, out = seizures(root), rd("replay.jsonl"), {}
    out["errors"] = [r for r in rows + rd("imitation.jsonl") if "error" in r]
    rows = [r for r in rows if "error" not in r]
    for name, ecg in (("with_ecg", True), ("ecg_hidden", False)):
        q = [r for r in rows if r["ecg"] == ecg]
        hours = {}
        for r in q:
            hours[r["patient"]] = hours.get(r["patient"], 0) + r["seconds"] / 3600

        def per(types, key="alarms", q=q, hours=hours):
            k = {}
            for r in q:
                k[r["patient"]] = k.get(r["patient"], 0) + sum(a["type"] in types and not near(a, of_file(r["file"], sz) or []) for a in r[key])
            return {"rate": rate(k, hours), "by_patient": k}

        out[name] = {"hours": {p: round(h, 1) for p, h in hours.items()}, "with_ecg_channel": sorted({r["patient"] for r in q if r["has_ecg"]}),
                     "red": per(RED), "fast": per(RED[1:]), "pulse": per(("pulse_unverified",)),
                     "near_seizures": sum(a["type"] in RED and near(a, of_file(r["file"], sz) or []) for r in q for a in r["alarms"])}
        if ecg:
            out[name]["first_detector"] = per(("iic",), "old")
            out[name]["alarms"] = [{"file": r["file"], **a} for r in q for a in r["alarms"] if a["type"] in RED]
    if before:
        out["read_as_a_whole_red"] = offline(root, before)
    im = [r for r in rd("imitation.jsonl") if "error" not in r]
    if im:
        out["imitation"] = m = {"pieces": len(im), "with_ecg_channel": sum(r["has_ecg"] for r in im)}
        short = [{**t, "bg": r["patient"], "new": marked(r["short"], t), "alarm": told(r["short"], t["t0"], t["dur"] + 80) is not None, "old": marked(r["short"], t, "old")}
                 for r in im for t in r["trains"]]
        for name, ok in (("visible", lambda t: t["kind"] == "real" and t["uv"] / t["level"] >= VISIBLE and t["dur"] >= 10),
                         ("faint", lambda t: t["kind"] == "real" and t["uv"] / t["level"] < VISIBLE and t["dur"] >= 10), ("control", lambda t: t["kind"] == "ctrl")):
            g = [t for t in short if ok(t)]
            m[name] = {k: share(g, lambda t: t[k], "bg") for k in ("new", "old")}  # noqa: B023
        for name, t0, within in (("late", "start_s", LATE_S), ("whole", None, WHOLE_S)):
            for ecg in ("ecg", "no_ecg"):
                g = [{**r, "q": r[f"{name}_{ecg}"], "t": r[t0] if t0 else 0.0} for r in im if ecg == "no_ecg" or r["has_ecg"]]
                any_ = (*RED, "pulse_unverified")
                d = [v for r in g if (v := told(r["q"], r["t"], within)) is not None]
                one = m[f"{name}_{ecg}"] = {"red": share(g, lambda r: told(r["q"], r["t"], within) is not None), "red_or_pulse": share(g, lambda r: told(r["q"], r["t"], within, any_) is not None),  # noqa: B023
                                            "seconds_to_alarm": [round(float(v)) for v in np.percentile(d, [10, 50, 90])] if d else None}
                if ecg == "ecg":
                    one["first_detector"] = share(g, lambda r: told(r["q"], r["t"], within, ("iic",), "old") is not None)  # noqa: B023
    Path(dst).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({**out, "errors": len(out["errors"])}, ensure_ascii=False))


def main(argv):
    if argv[0] == "summary":
        return summary(Path(argv[1]), *argv[2:])
    kind, folder = argv[0], Path(argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    part = next((a for a in argv[2:] if re.fullmatch(r"\d+/\d+", a)), "0/1")
    a, b = map(int, part.split("/"))
    limit = float(next((q[8:] for q in argv if q.startswith("--limit=")), 0))
    rest = [q for q in argv[2:] if q != part and not q.startswith("--")]
    files = sorted(Path(rest[0]).glob("PN*/*.edf"))
    f = folder / f"{kind}.jsonl"
    rows = [json.loads(s) for s in f.read_text().splitlines()] if f.exists() else []
    if kind == "replay":
        done = {(r["file"], r["ecg"]) for r in rows}
        todo, fn = [(p, e, limit) for p in files for e in (True, False) if (p.name, e) not in done], replay
        todo.sort(key=lambda i: -i[0].stat().st_size)
    else:
        sz, by, done = seizures(rest[0]), {}, {(r["file"], r["piece"], r["variant"]) for r in rows}
        for p in files:
            for t in np.arange(0, length(p) - PIECE_S, PIECE_S):
                if not near({"t0": t, "t1": t + PIECE_S}, of_file(p.name, sz) or []):
                    by.setdefault(p.parent.name, []).append((p, float(t)))
        todo, fn = [], imitation
        for q in sorted(by):
            pick = np.random.default_rng([SEED, sum(map(ord, q))]).permutation(len(by[q]))[:N_PIECES]
            todo += [(*by[q][i], v, rest[1]) for i in pick for v in range(N_VARIANTS) if (by[q][i][0].name, by[q][i][1], v) not in done]
    todo = todo[a::b]
    with warnings.catch_warnings(), ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex, f.open("a") as o:
        warnings.simplefilter("ignore")
        for r in ex.map(fn, todo):
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
            o.flush()
    print(kind, part, len(todo))


if __name__ == "__main__":
    main(sys.argv[1:])
