"""Increment 160: the periodic detector on healthy children with an ECG channel (docs/preregistration_increment160.md).

    PYTHONPATH=src:scripts python scripts/assess_hk1k.py children DIR [PART/PARTS] ZIP AGES.csv LIB.npz
    PYTHONPATH=src:scripts python scripts/assess_hk1k.py adults|others DIR [PART/PARTS]     # only the warning about an unchecked pulse
    PYTHONPATH=src:scripts python scripts/assess_hk1k.py summary DIR docs/increment160_assess.json

Helsinki Kids 1K (Zenodo 17138539, CC BY 4.0): 1032 children, 15 min each, 19 channels and an ECG, reports read as normal.
Children are split by crc32(file name) % 3. Only part 0 is opened here; parts 1 and 2 stay closed for the next versions.
Runs can be repeated: what is already in DIR is not computed again.
"""
import csv
import json
import os
import re
import sys
import tempfile
import warnings
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

from assess_periodic_shape import setup, signal  # noqa: E402

SEED, FAST, TRAIN_S, OPEN_PART = 160, 1.2, 600, 0
BANDS = (("0", 0, 1), ("1-5", 1, 6), ("6-11", 6, 12), ("12-16", 12, 99))


def part(name: str) -> int:
    return zlib.crc32(Path(name).stem.encode()) % 3


def slim(events) -> list[dict]:
    return [{"doubt": e.metadata.get("periodic_doubt"), "t0": e.t_start, "t1": e.t_end, "hz": e.acns.frequency_hz, "score": e.evidence[2].value} for e in events]


def own_beat(x, band, qrs) -> dict:
    """The pulse found in the EEG alone against the ECG channel: share of its beats at one and the same distance from a QRS."""
    from neurolens.layer4_detect import periodic_discharges as shapes

    p = shapes.find_heartbeat(x, band)
    r = {"found": p is not None}
    if p is not None and qrs is not None and len(qrs) >= 20:
        t = np.asarray(qrs)
        d = np.array([v / shapes.FS - t[np.argmin(np.abs(t - v / shapes.FS))] for v in p])
        r["match"] = round(float(max((np.abs(d - c) < .05).mean() for c in np.arange(-.3, .31, .02))), 3)
    return r


def child(name, age, zip_path, lib, with_train):
    from neurolens.layer4_detect import periodic_discharges as shapes
    from periodic_imitations import lasting

    cfg, model = setup()
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as d:
        sig, art = signal("rehearsal", (name, False, age, Path(z.extract(name, d))))
    x, qrs = shapes.prepare(sig), art.ecg_qrs_times_s if art.ecg_present else None
    band = shapes.heart_band(age)
    readable = qrs is not None and len(qrs) >= 20 and shapes._steady_seconds(np.round(np.asarray(qrs) * shapes.FS).astype(int), *band) >= .5 * x.shape[1] / shapes.FS
    low = sig.model_copy(update={"signal": x.astype(np.float32), "channel_names": [shapes._NAMES[c] for c in shapes.CHANNELS], "sampling_rate_hz": shapes.FS})

    def marks(y, q):
        return slim(shapes.detect(low.with_signal(y.astype(np.float32)), model, cfg.thresholds, q))

    r = {"seconds": round(x.shape[1] / shapes.FS), "ecg": bool(readable), "own_beat": own_beat(x, band, qrs), "with_ecg": marks(x, qrs), "no_ecg": marks(x, None)}
    if with_train:
        x = x[:, :int(TRAIN_S * shapes.FS)]
        with np.load(lib) as z:
            one, t = lasting(x, np.random.default_rng([SEED, zlib.crc32(name.encode())]), {k: z[k] for k in z.files}, .95 * x.shape[1] / shapes.FS, .75, 2.3)
        t.pop("times")
        q = None if qrs is None else [v for v in qrs if v < TRAIN_S]
        r["train"] = {**{k: t[k] for k in ("hz", "cv", "uv", "kind")}, "source": t.get("patient"), "with_ecg": marks(x + one, q), "no_ecg": marks(x + one, None)}
    return r


def warning_only(kind, key):
    """Adults: is there a warning? The marks after the subtraction are needed only when there is a candidate."""
    from neurolens.layer4_detect import periodic_discharges as shapes

    cfg, model = setup()
    sig, _ = signal(kind, key)
    x = shapes.prepare(sig)
    if x is None:
        return {"missing": True}
    p = shapes.find_heartbeat(x, shapes.heart_band(sig.patient.age_years))
    if p is None:
        return {"beat": False, "warning": False}
    rate = shapes.FS / float(np.median(np.diff(p)))
    c = [c for c in shapes.chains(x) if c["hz"] <= shapes.MAX_HZ and abs(c["hz"] / rate - 1) <= shapes.PULSE_RATE_TOLERANCE]
    if not c or max(model.decision(np.array([k["x"] for k in c]))) < model.meta["critical_threshold"]:
        return {"beat": True, "warning": False}
    return {"beat": True, "warning": any(e["doubt"] == "no_ecg" for e in slim(shapes.detect(sig, model, cfg.thresholds, None)))}


def run(item):
    kind, key, extra = item
    base = {"set": kind, "id": key[0] if kind != "others" else f"{key[0]}/{key[1].subject}/{key[1].record_id}"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "children":
                return {**base, "age": key[1], **child(*key, *extra)}
            return {**base, **(warning_only("nmt", key) if kind == "adults" else warning_only(*key))}
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


def items(kind, paths):
    if kind == "children":
        z, ages, lib = paths
        with open(ages, encoding="utf-8-sig") as f:
            rows = sorted((r[0], float(r[1])) for r in list(csv.reader(f))[1:])
        with zipfile.ZipFile(z) as q:
            there = set(q.namelist())
        mine = [(n, a) for n, a in rows if part(n) == OPEN_PART and n in there]
        return [(kind, k, (z, lib, i % 2 == 0)) for i, k in enumerate(mine)]
    import assess_periodic_pulse as pulse

    return [("adults", i[1], ()) if kind == "adults" else ("others", i[1], ()) for i in pulse.items("normals" if kind == "adults" else "others", None)]


def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {"k": int(k), "n": int(n), "share": round(p, 4), "low": round(float((c - h) / d), 4), "high": round(float((c + h) / d), 4)}


def gain(a, b, seed=0):
    """Paired difference of shares b - a with a bootstrap interval."""
    d = np.asarray(b, float) - np.asarray(a, float)
    s = d[np.random.default_rng(seed).integers(0, len(d), (5000, len(d)))].mean(1)
    return {"gain": round(float(d.mean()), 4), "low": round(float(np.percentile(s, 2.5)), 4), "high": round(float(np.percentile(s, 97.5)), 4), "n": len(d)}


def red(ev):
    return any(e["doubt"] is None for e in ev)


def yellow(ev):
    return any(e["doubt"] in (None, "unsure") for e in ev)


def warned(ev):
    return any(e["doubt"] == "no_ecg" for e in ev)


def summary(folder):
    rows = {k: [json.loads(s) for s in p.read_text().splitlines()] if (p := Path(folder) / f"{k}.jsonl").exists() else [] for k in ("children", "adults", "others")}
    out = {"errors": {k: [r for r in v if "error" in r] for k, v in rows.items()}}
    good = [r for r in rows["children"] if "error" not in r]
    out["children"] = {}
    for name, lo, hi in (("all", 0, 99), *BANDS):
        q = [r for r in good if lo <= r["age"] < hi]
        m = [r["own_beat"]["match"] for r in q if "match" in r["own_beat"]]
        out["children"][name] = {
            "n": len(q), "ecg_readable": sum(r["ecg"] for r in q),
            **{f"{f.__name__}_{mode}": wilson(sum(f(r[mode]) for r in q), len(q)) for mode in ("with_ecg", "no_ecg") for f in (red, yellow)},
            "warning_no_ecg": wilson(sum(warned(r["no_ecg"]) for r in q), len(q)), "warning_with_ecg": sum(warned(r["with_ecg"]) for r in q),
            "own_beat_found": sum(r["own_beat"]["found"] for r in q), "own_beat_compared": len(m), "own_beat_is_the_heart": sum(v >= .5 for v in m)}
    trains = [r["train"] for r in good if "train" in r and r["ecg"]]
    out["trains"] = {}
    for name, ok in (("fast", lambda t: t["hz"] >= FAST), ("slow", lambda t: t["hz"] < FAST)):
        q = [t for t in trains if ok(t)]
        a, b = [red(t["no_ecg"]) for t in q], [red(t["with_ecg"]) for t in q]
        w = [red(t["no_ecg"]) or warned(t["no_ecg"]) for t in q]
        out["trains"][name] = {"n": len(q), "red_no_ecg": wilson(sum(a), len(q)), "red_or_warning_no_ecg": wilson(sum(w), len(q)), "red_with_ecg": wilson(sum(b), len(q)),
                               "warning_gain": gain(a, w), "ecg_gain": gain(a, b)}
    for k in ("adults", "others"):
        q = [r for r in rows[k] if "error" not in r and not r.get("missing")]
        out[k] = {"beat": sum(r["beat"] for r in q), "warning": wilson(sum(r["warning"] for r in q), len(q))}
    return out


def main(argv):
    if argv[0] == "summary":
        s = summary(argv[1])
        Path(argv[2]).write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n")
        return print(json.dumps({k: v for k, v in s.items() if k != "errors"}, ensure_ascii=False), {k: len(v) for k, v in s["errors"].items()})
    kind, folder = argv[0], Path(argv[1])
    share = next((a for a in argv[2:] if re.fullmatch(r"\d+/\d+", a)), "0/1")
    a, b = map(int, share.split("/"))
    paths = [p for p in argv[2:] if p != share]
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{kind}.jsonl"
    have = {json.loads(s)["id"] for s in f.read_text().splitlines()} if f.exists() else set()
    name = lambda i: i[1][0] if kind != "others" else f"{i[1][0]}/{i[1][1].subject}/{i[1][1].record_id}"  # noqa: E731
    todo = [i for i in items(kind, paths)[a::b] if name(i) not in have]
    n = 0
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex, open(f, "a") as o:
        for r in ex.map(run, todo):
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
            o.flush()
            n += 1
    print(kind, share, n, "of", len(todo))


if __name__ == "__main__":
    main(sys.argv[1:])
