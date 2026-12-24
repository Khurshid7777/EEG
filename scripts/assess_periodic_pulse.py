"""Increment 159: periodic discharges that fill the recording are no longer subtracted as the heartbeat (docs/preregistration_increment159.md).

    PYTHONPATH=src:scripts python scripts/assess_periodic_pulse.py trains|normals|others|siena|short DIR [LIB.npz] [PART/PARTS]
    PYTHONPATH=src:scripts python scripts/assess_periodic_pulse.py fetch EDF_DIR; ... siena9 DIR EDF_DIR      # amendment 1
    PYTHONPATH=src:scripts python scripts/assess_periodic_pulse.py summary DIR docs/increment159_assess.json

``trains2``: the next 160 recordings with new trains; ``siena9``: two pieces of 20 min from each file of the nine other Siena patients.
Before = the same code with the check of the beat switched off. The marks are searched again only where the beats differ.
"""
import json
import os
import random
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

from assess_periodic_shape import KINDS, setup, share, signal  # noqa: E402

SEED, N_TRAINS, FAST = 159, 160, 1.2
RED, ANY = 4.2, 3.2
SIENA9, PIECE_S = ("PN00", "PN05", "PN07", "PN09", "PN11", "PN12", "PN13", "PN16", "PN17"), 1200.0
BASE = "https://physionet-open.s3.amazonaws.com/siena-scalp-eeg/1.0.0/"


def beats(x, band, check=True):
    from neurolens.layer4_detect import periodic_discharges as shapes

    keep = shapes.discharge_not_beat
    shapes.discharge_not_beat = keep if check else lambda s: -1.0
    try:
        return shapes.find_heartbeat(x, band)
    finally:
        shapes.discharge_not_beat = keep


def best(x, p, t0=0.0, t1=1e9, long=False):
    """Score of the best chain that shares more than 6 s with t0..t1; -9 when there is none."""
    from neurolens.layer4_detect import periodic_discharges as shapes

    found = [c for c in shapes.chains(x if p is None else shapes.subtract_heartbeat(x, p)) if c["hz"] <= shapes.MAX_HZ and not (long and shapes.eye_movement(c["field"]))]
    s = setup()[1].decision(np.array([c["x"] for c in found])) if found else []
    return round(max([float(v) for c, v in zip(found, s) if min(c["t1"], t1) - max(c["t0"], t0) > 6] or [-9.0]), 2)


def compare(x, band, always=False, spans=((0.0, 1e9),), long=False):
    """Before and after on one signal: the best score in every span"""
    old, new = beats(x, band, False), beats(x, band)
    same = (old is None and new is None) or (old is not None and new is not None and np.array_equal(old, new))
    r = {"beat_before": old is not None, "beat_after": new is not None, "same": same}
    if same and not always:
        return r
    r["before"] = [best(x, old, *s, long) for s in spans]
    r["after"] = r["before"] if same else [best(x, new, *s, long) for s in spans]
    return r


def run(item):
    from neurolens.layer4_detect import periodic_discharges as shapes
    from periodic_imitations import insert, lasting

    kind, key, lib = item
    name = [str(getattr(k, "name", k)) for k in key] if isinstance(key, tuple) else [str(key)]
    base = {"set": kind, "key": name}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind in ("siena", "siena9"):
                import assess_periodic_longterm as longterm

                path, a, b, duration = key
                sig, qrs = longterm.prepared(path, a, b, duration)
                x, band = shapes.prepare(sig), shapes.heart_band(sig.patient.age_years)
                # with a readable ECG channel the beat never comes from the EEG
                if qrs is not None and len(qrs) >= 20 and shapes._steady_seconds(np.round(np.asarray(qrs) * shapes.FS).astype(int), *band) >= .5 * x.shape[1] / shapes.FS:
                    base["ecg"] = True
                return {**base, "patient": path.parent.name, **compare(x, band, long=True)}
            if kind == "others":
                sig, art = signal(key[0], key[1])
                x = shapes.prepare(sig)
                if x is None:
                    return {**base, "key": [key[0], str(key[1].subject)], "missing": True}
                return {**base, "key": [key[0], str(key[1].subject), str(key[1].record_id)], **compare(x, shapes.heart_band(key[1].age_years))}
            i, _, age = key[:3]
            x, band = shapes.prepare(signal("nmt", (i, False, age))[0]), shapes.heart_band(age)
            if kind == "normals":
                return {**base, **compare(x, band)}
            with np.load(lib) as z:
                library = {k: z[k] for k in z.files}
            if kind == "short":                                         # the trains of increment 156 (12-35 s)
                y, trains, _ = insert(x, np.random.default_rng([156, i, key[3]]), library, KINDS)
                return {**base, **compare(y, band, spans=[(t["t0"], t["t1"]) for t in trains])}
            x = x[:, :int(600 * shapes.FS)]
            one, t = lasting(x, np.random.default_rng([SEED if kind == "trains" else SEED + 10000, i]), library, .95 * x.shape[1] / shapes.FS)
            t.pop("times")
            y, a = x + one, int(x.shape[1] / 2 - 25 * shapes.FS)
            cut = compare(y[:, a:a + int(50 * shapes.FS)], band, always=True)
            return {**base, "patient": str(i), "source": t.get("patient"), **{k: v for k, v in t.items() if k != "patient"}, **compare(y, band, always=True),
                    "cut": {k: cut[k] for k in ("before", "after", "same")}}
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


def fetch(folder):
    """The pieces at a quarter and at three quarters of every file, as small EDF files (HTTP ranges)."""
    import urllib.request

    def get(url, a, b):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=120) as f:
            d = f.read()
        assert len(d) == b - a, (url, len(d), b - a)
        return d

    def one(job):
        name, q = job
        dst = Path(folder) / name.split("/")[0] / f"{Path(name).stem}_{q}.edf"
        if dst.exists():
            return
        head = get(BASE + name, 0, 256)
        size, n, sec, ns = int(head[184:192]), int(head[236:244]), float(head[244:252]), int(head[252:256])
        head += get(BASE + name, 256, size)
        per = 2 * sum(int(head[256 + 216 * ns + 8 * k:264 + 216 * ns + 8 * k]) for k in range(ns))
        count = int(PIECE_S / sec)
        first = min(max(0, int(n * (.25 if q == 1 else .75)) - count // 2), n - count)
        assert first >= 0, (name, n * sec)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.with_suffix(".part").write_bytes(head[:236] + f"{count:<8d}".encode() + head[244:] + get(BASE + name, size + first * per, size + (first + count) * per))
        dst.with_suffix(".part").rename(dst)

    from concurrent.futures import ThreadPoolExecutor

    names = (Path(__file__).resolve().parents[1] / "data/physionet/siena/RECORDS").read_text().split()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, [(n, q) for n in names if n[:4] in SIENA9 for q in (1, 2)]))


def items(kind, lib):
    import assess_periodic

    if kind == "others":
        return [(kind, k, None) for k in assess_periodic.items("others")]
    if kind == "siena9":
        return [(kind, (p, 0.0, PIECE_S, PIECE_S), None) for p in sorted(Path(lib).glob("PN*/*.edf"))]
    if kind == "siena":
        import pyedflib

        from neurolens.layer4_detect.periodic_discharges import pieces

        out = []
        for p in sorted((assess_periodic.ROOT / "data/physionet/siena").glob("PN*/*.edf")):
            r = pyedflib.EdfReader(str(p))
            d = float(r.getFileDuration())
            r.close()
            out += [(kind, (p, a, b, d), None) for a, b in pieces(d)]
        return out
    if kind == "short":
        return [(kind, (*k[1], v), lib) for v in range(4, 8) for k in assess_periodic.items("imitation")]
    normals = [k[1] for k in assess_periodic.items("normals")]
    if kind in ("trains", "trains2"):
        random.Random(SEED).shuffle(normals)
        normals = normals[:N_TRAINS] if kind == "trains" else normals[N_TRAINS:2 * N_TRAINS]
    return [(kind, k, lib) for k in normals]


KINDS_ALL = ("trains", "trains2", "normals", "others", "siena", "siena9", "short")


def summary(folder, dst):
    rows = {k: [json.loads(x) for p in [Path(folder) / f"{k}.jsonl"] if p.exists() for x in p.read_text().splitlines()] for k in KINDS_ALL}
    out = {"errors": {k: [r["error"] for r in v if "error" in r][:5] for k, v in rows.items() if any("error" in r for r in v)}}
    t = [r for r in rows["trains"] + rows["trains2"] if "error" not in r]

    def pair(q, get):
        o = {w: {"red": share(q, lambda r: get(r)[w][0] >= RED), "any": share(q, lambda r: get(r)[w][0] >= ANY)} for w in ("before", "after")}
        if q:
            d = {n: np.array([(get(r)["after"][0] >= lim) - (get(r)["before"][0] >= lim) for r in q], float) for n, lim in (("red", RED), ("any", ANY))}
            i = np.random.default_rng(0).integers(0, len(q), (2000, len(q)))
            o["gain"] = {n: [round(float(v.mean()), 3), *np.round(np.percentile(v[i].mean(1), [2.5, 97.5]), 3).tolist(), int((v > 0).sum()), int((v < 0).sum())] for n, v in d.items()}
        return o

    cuts = {"all": lambda r: True, "fast": lambda r: r["hz"] >= FAST, "slow": lambda r: r["hz"] < FAST, **{k: (lambda r, k=k: r["kind"] == k) for k in ("real", "both", "synth")}}
    out["trains_10_min"] = {k: pair([r for r in t if f(r)], lambda r: r) for k, f in cuts.items()}
    out["trains_50_s"] = {k: pair([r for r in t if f(r)], lambda r: r["cut"]) for k, f in cuts.items()}
    for k in KINDS_ALL[2:]:
        q = [r for r in rows[k] if "error" not in r and "missing" not in r]
        c = [r for r in q if not r["same"]]
        out[k] = {"n": len(q), "with_ecg": sum("ecg" in r for r in q), "beats_before": sum(r["beat_before"] for r in q), "beats_after": sum(r["beat_after"] for r in q), "changed": len(c),
                  **{f"{n}_{w}": sum(s >= lim for r in c for s in r[w]) for n, lim in (("red", RED), ("any", ANY)) for w in ("before", "after")},
                  "list": [[*r["key"][:3], r["before"], r["after"]] for r in c if max(r["before"] + r["after"]) >= ANY][:20]}
    Path(dst).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


def main(argv):
    if argv[0] == "summary":
        return summary(*argv[1:3])
    if argv[0] == "fetch":
        return fetch(argv[1])
    kind, folder = argv[0], Path(argv[1])
    lib = argv[2] if kind == "siena9" else next((a for a in argv[2:] if a.endswith(".npz")), None)
    part, parts = map(int, next((a for a in argv[2:] if re.fullmatch(r"\d+/\d+", a)), "0/1").split("/"))
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / f"{kind}.jsonl"
    todo = items(kind, lib)[part::parts]
    with ProcessPoolExecutor(int(os.environ.get("NP", "4"))) as ex, dst.open("a", encoding="utf-8") as o:
        for r in ex.map(run, todo):
            o.write(json.dumps(r) + "\n")
    print(kind, part, parts, len(todo))


if __name__ == "__main__":
    main(sys.argv[1:])
