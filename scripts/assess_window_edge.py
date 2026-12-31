"""Increment 193: the present model on the seconds the monitor really sees (the edge of the window) and on undistorted ones, 5 s later.

    python scripts/assess_window_edge.py edge OUT_DIR CLEAN_DIR [NORMALS_LIST.json]     features as in the monitor for the same recordings
    python scripts/assess_window_edge.py check EDGE_DIR OPINION.csv SUMMARY.json
    python scripts/assess_window_edge.py run EDGE_DIR CLEAN_DIR EDGE_NORMALS CLEAN_NORMALS
"""
import csv
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
WIN, STEP, LEVEL, LOUD, HOLD, PIECE = 30, 5, 0.7, 1.3, 5, 600
OLD = ROOT / "configs/models/ictal_gbm_realtime_v2.json"


def piece(job):
    """Epochs of the windows that end at a+5, a+10 ... b; the first window of a recording gives all its epochs."""
    import pyedflib

    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.layer1_ingest.electrodes import is_eeg_channel, normalize_channel_name
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference
    from neurolens.layer3_features.epoch_fast import epoch_arrays
    from neurolens.pipeline.config_loader import load_configs

    path, a, b, small, gain = job                      # small: 19 electrodes at 200 Hz; gain: a louder beginning of what follows second a
    cfg, lo = load_configs().filters, a if gain else max(0, a - WIN + STEP)
    with pyedflib.EdfReader(path) as r:
        names, data, fs = [], [], None
        for i in range(r.signals_in_file):
            n = normalize_channel_name(r.getLabel(i))
            f = int(round(r.getSampleFrequency(i)))
            if is_eeg_channel(n) and n not in names and f == (fs or f):
                fs = f
                names.append(n)
                data.append(r.readSignal(i, lo * fs, (b - lo) * fs))
    x, out = np.array(data), []
    if small:
        from math import gcd

        from scipy.signal import resample_poly

        from neurolens.layer1_ingest.file_check import STANDARD_1020

        idx = [i for i, n in enumerate(names) if n in STANDARD_1020]
        names, g = [names[i] for i in idx], gcd(200, fs)
        x, fs = resample_poly(x[idx], 200 // g, fs // g, axis=1), 200
    x = x.astype(np.float32)
    if gain:
        x[:, :25 * fs] *= gain
    first = lo + WIN if gain or lo == 0 else a + STEP
    for end in range(first, b + 1, STEP):
        w = x[:, (end - WIN - lo) * fs:(end - lo) * fs]
        s = rereference(apply_filters(UnifiedSignal(signal=w, sampling_rate_hz=fs, channel_names=names, reference="original"), cfg), "average").signal
        out.append(epoch_arrays(s if end == first and (gain or lo == 0) else s[:, -(STEP + 1) * fs:], fs, rhythm=False))
    return {k: np.vstack([o[k] for o in out]).astype(np.float32) for k in out[0] if k != "epoch_relpow"}, {k: np.vstack([o["epoch_relpow"][k] for o in out]).astype(np.float32) for k in out[0]["epoch_relpow"]}


def edge(out, clean, listing=None, small=False):
    import pyedflib

    out.mkdir(parents=True, exist_ok=True)
    where = {p.stem: p for p in (ROOT / "data/physionet").rglob("*.edf")}
    if listing:
        where = {f"{r['set']}_{r['id']}": ROOT / r["path"] for r in json.loads(Path(listing).read_text())}
    with ProcessPoolExecutor(4) as pool:
        for p in sorted(Path(clean).glob("*.pkl")):
            dst, src = out / p.name, where[p.stem]
            if dst.exists():
                continue
            c, tmp = pickle.load(open(p, "rb")), None
            try:
                with pyedflib.EdfReader(str(src)) as r:
                    total = int(r.getFileDuration()) // STEP * STEP
            except OSError:                                   # the Oslo record with an impossible start time
                raw, tmp = src.read_bytes(), out / "tmp.edf"
                tmp.write_bytes(raw[:176] + b"00.00.00" + raw[184:])
                src = tmp
                with pyedflib.EdfReader(str(src)) as r:
                    total = int(r.getFileDuration()) // STEP * STEP
            got = list(pool.map(piece, [(str(src), a, min(a + PIECE, total), small, 0) for a in range(0, total, PIECE)]))
            d = {k: np.vstack([g[0][k] for g in got]) for k in got[0][0]}
            d["epoch_relpow"] = {k: np.vstack([g[1][k] for g in got]) for k in got[0][1]}
            d.update(names=c["names"], file=c["file"], seizures=c["seizures"], total=len(d["epoch_rms"]))
            assert d["epoch_rms"].shape[1] == c["epoch_rms"].shape[1]
            dst.write_bytes(pickle.dumps(d))
            print(p.stem, len(d["epoch_rms"]), flush=True)
            if tmp:
                tmp.unlink()


def loud_piece(job):
    f, on, off, lead = job
    a = int(on) - lead
    d, rel = piece((str(f), a, a + 1200, False, 3.0))
    return {**d, "epoch_relpow": rel, "file": f.name, "seizures": [(lead, lead + off - on)]}


def second(out, test, test19, new):
    """The other half of the conditions of increment 191: 19 electrodes and a loud beginning, as the monitor sees them."""
    import pyedflib
    from assess_alarm_reference import seizures

    edge(Path(out) / "test19", test19, None, True)
    jobs = []
    for f, a, b in seizures():
        if f.parent.name in ("chb06", "PN01", "PN03", "PN06", "PN10", "PN14"):
            with pyedflib.EdfReader(str(f)) as r:
                total = r.getFileDuration()
            jobs += [(f, a, b, lead) for lead in (120, 480) if a >= lead and int(a) - lead + 1200 <= total]
    (Path(out) / "loud").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for (f, a, _, lead), d in zip(jobs, pool.map(loud_piece, jobs)):
            (Path(out) / "loud" / f"{f.stem}_{int(a)}_{lead}.pkl").write_bytes(pickle.dumps(d))
    print(len(jobs), "loud pieces")


def new_curve(job):
    p, new = job
    from neurolens.layer4_detect import ml_ictal as M
    from train_monitor_model import smooth

    d, part = pickle.load(open(p[0], "rb")), slice(None)
    rms = d["epoch_rms"].astype(float)
    sz = d["seizures"]
    if p[1] is not None:                                      # a loud beginning, cut out of the clean features
        on, off, lead = p[1]
        a = int(on) - lead
        part, sz = slice(a, a + 1200), [(lead, lead + off - on)]
        rms = rms[part].copy()
        rms[:25] *= 3
    X = M.StreamingFeaturizerV6(LOUD).push(rms, d["epoch_band_conc"][part], d["epoch_domfreq"][part], {k: v[part] for k, v in d["epoch_relpow"].items()}, d["epoch_rho"][part])
    return d["file"], sz, np.concatenate([np.zeros(HOLD), smooth(M.load_model(new).predict_proba(X))])


def against(e, c, new):
    """Folders of 193 (edge) and of 191 (clean)."""
    e, c = Path(e), Path(c)

    def go(jobs):
        with ProcessPoolExecutor(4) as pool:
            return list(pool.map(new_curve, [(j, new) for j in jobs]))
    files = lambda q: [(p, None) for p in sorted((c / q).glob("*.pkl"))]  # noqa: E731
    A, B = {q: curves(e / q) for q in ("test", "normals", "test19", "loud")}, {q: go(files(q)) for q in ("test", "normals", "test19")}
    loud = []
    for p in sorted((e / "loud").glob("*.pkl")):
        stem, on, lead = p.stem.rsplit("_", 2)
        sz = next(s for s in pickle.load(open(c / "test" / (stem + ".pkl"), "rb"))["seizures"] if int(s[0]) == int(on))
        loud.append((c / "test" / (stem + ".pkl"), (*sz, int(lead))))
    B["loud"] = go(loud)

    def tell(name, a, b):
        x, y = events(a), events(b)
        print(f"{name}: found {x['found']} -> {y['found']} of {x['n']}, delay {x['late']:.0f} -> {y['late']:.0f} s, others {x['rate']:.2f} -> {y['rate']:.2f}/h ({x['other']} -> {y['other']})")
        return x, y
    for who in sorted({r[0][:4] for r in A["test"]}):
        tell("  " + who, *([r for r in q["test"] if r[0][:4] == who] for q in (A, B)))
    x, y = tell("six patients", A["test"], B["test"])
    o, oy = tell("Oslo", *([r for r in q["normals"] if r[0].startswith("sub")] for q in (A, B)))
    m, my = tell("NMT normals", *([r for r in q["normals"] if not r[0].startswith("sub")] for q in (A, B)))
    s, sy = tell("Siena as 19 electrodes", A["test19"], B["test19"])
    l, ly = tell("loud beginning", A["loud"], B["loud"])
    full = events([r for r in B["test"] if r[0].startswith("PN")])["found"]
    ok = {"T1": y["found"] >= x["found"] - 1, "T2": y["rate"] <= .9 * x["rate"], "T3": oy["rate"] <= .5 * o["rate"], "T4": my["rate"] <= .35 * m["rate"],
          "T5": sy["found"] >= s["found"] - 1 and sy["found"] >= full - 2, "T6": ly["found"] >= l["found"] - 2, "T7": y["late"] <= x["late"] + 7}
    print("Siena full, new:", full, ok, "ALL" if all(ok.values()) else "NOT ALL")


def curve(p):
    from neurolens.layer4_detect import ml_ictal as M
    from train_monitor_model import smooth

    d = pickle.load(open(p, "rb"))
    X = M.StreamingFeaturizer(LOUD).push(d["epoch_rms"], d["epoch_band_conc"], d["epoch_domfreq"], d["epoch_relpow"])
    return d["file"], d["seizures"], smooth(M.load_model(OLD).predict_proba(X))


def curves(folder):
    with ProcessPoolExecutor(4) as pool:
        return list(pool.map(curve, sorted(Path(folder).glob("*.pkl"))))


def later(rows, s):
    return [(f, sz, np.concatenate([np.zeros(s), p])) for f, sz, p in rows]


def alarms(p):
    """As the monitor: it looks every 5 s, the run must be going on in the newest second; a reminder not earlier than after 60 s."""
    out = []
    for end in range(WIN, len(p) + 2, STEP):
        k = end - 2                                       # index of the newest epoch of the window
        if p[k - 4:k + 1].min() >= LEVEL and (not out or end - out[-1] >= 60):
            out.append(end)
    return out


def episodes(t):
    return [q for i, q in enumerate(t) if i == 0 or q - t[i - 1] > 95]


def events(items):
    n = found = other = 0
    late, h = [], 0.0
    for _, sz, p in items:
        t = alarms(p)
        near = lambda q: any(a - 30 <= q <= b + 60 for a, b in sz)  # noqa: E731
        for a, b in sz:
            hit = [q for q in t if a - 30 <= q <= b + 60]
            n, found = n + 1, found + bool(hit)
            late += [min(hit) - a] if hit else []
        other += len(episodes([q for q in t if not near(q)]))
        h += len(p) / 3600
    return {"n": n, "found": found, "late": float(np.median(late)) if late else np.nan, "other": other, "rate": other / max(h, 1e-9)}


def check(folder, opinion, summary):
    p = np.array([float(r["present"]) for r in csv.DictReader(open(opinion))])
    q = curve(Path(folder) / "PN06-5.pkl")[2]
    m = min(len(p), len(q))
    print("PN06-5: correlation", round(float(np.corrcoef(p[:m], q[:m])[0, 1]), 4), "largest difference", round(float(np.abs(p[:m] - q[:m]).max()), 4))
    q = curve(Path(folder) / "PN10-4.5.6.pkl")[2]
    real = [round(a["t_end"]) for a in json.load(open(summary))["alarms"] if a["type"] == "seizure"]
    print("PN10-4.5.6: monitor   ", real, len(episodes(real)))
    print("            recomputed", alarms(q), len(episodes(alarms(q))))


def run(e, c, en, cn):
    A, B, An, Bn = curves(e), later(curves(c), HOLD), curves(en), later(curves(cn), HOLD)
    assert [r[0] for r in A] == [r[0] for r in B] and [r[0] for r in An] == [r[0] for r in Bn]

    def tell(name, a, b):
        x, y = events(a), events(b)
        print(f"{name}: found {x['found']} -> {y['found']} of {x['n']}, delay {x['late']:.0f} -> {y['late']:.0f} s, others {x['rate']:.2f} -> {y['rate']:.2f}/h ({x['other']} -> {y['other']})")
        return x, y
    for who in sorted({r[0][:4] for r in A}):
        tell("  " + who, [r for r in A if r[0][:4] == who], [r for r in B if r[0][:4] == who])
    x, y = tell("six patients", A, B)
    xn, yn = tell("normals", An, Bn)
    ok = {"K1": y["found"] >= x["found"] - 1, "K2": y["rate"] <= .85 * x["rate"], "K3": yn["rate"] <= xn["rate"], "K4": y["late"] <= x["late"] + 7}
    print(ok, "ALL" if all(ok.values()) else "NOT ALL")


if __name__ == "__main__":
    {"edge": lambda o, *a: edge(Path(o), *a), "check": check, "run": run, "second": second, "against": against}[sys.argv[1]](*sys.argv[2:])
