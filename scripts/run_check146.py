"""Increment 146 (docs/preregistration_increment146.md): adaptive artefact threshold, real-data re-check (same protocol as 145)."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurolens.layer1_ingest.registry import ingest  # noqa: E402
from neurolens.outputs.connectivity import cell_connectivity  # noqa: E402
from neurolens.outputs.quality import CODES, quality_map  # noqa: E402
HELD = ["siena/PN10/PN10-4.5.6.edf", "siena/PN10/PN10-7.8.9.edf", "siena/PN14/PN14-4.edf"]

MAX_BYTES = 500_000_000
OUT = ROOT / "docs/increment146_analysis.json"
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/c145")
FAULTS = ["flat", "missing", "artefact", "mains", "hf"]


def records():
    files = json.loads((ROOT / "docs/increment11_metrics.json").read_text(encoding="utf-8"))["test_records"]
    out = []
    for f in files:
        db = "chbmit" if f.startswith("chb") else "siena"
        p = ROOT / "data/physionet" / db / f
        if p.exists() and p.stat().st_size <= MAX_BYTES:
            out.append((db, f, p))
    for h in HELD:
        p = ROOT / "data/physionet" / h
        if p.exists():
            out.append(("siena", h.split("/", 1)[1], p))
    return out


def decode(q):
    return np.frombuffer(base64.b64decode(q["map"]), np.uint8).reshape(len(q["channels"]), q["n_bins"])


def pair_vals(r, metric, band=2):
    nc = len(r["cells"])
    npairs = nc * (nc - 1) // 2
    w = np.array(r["whole"], float).reshape(2, 4, npairs)[metric, band] / 254
    iu = list(zip(*np.triu_indices(nc, 1)))
    cells = [(c["lobe"], c["side"]) for c in r["cells"]]
    return w, iu, cells


def one(db, name, path):
    s = ingest(path)
    x = np.asarray(s.signal, float)
    ch, fs = list(s.channel_names), float(s.sampling_rate_hz)
    mains_true = 60.0 if db == "chbmit" else 50.0
    res = {"db": db, "record": name, "fs": fs, "dur_s": x.shape[1] / fs}
    held = name.split("/")[-1] in [h.split("/")[-1] for h in HELD]
    res["held_out"] = held
    q = quality_map(x, ch, fs)
    if q is not None:
        qf = quality_map(x, ch, fs, adaptive=False)
        res["typ"], res["thr"], res["high_amp"] = q["typical_ptp_uv"], q["art_thr_uv"], q["high_amplitude"]
        res["same_as_fixed_quality"] = q["map"] == qf["map"]
        res["ok_share_fixed"] = qf["ok_share"]
        cf = cell_connectivity(x, ch, fs, adaptive=False)
        ca = cell_connectivity(x, ch, fs)
        res["same_as_fixed_conn"] = (cf is None and ca is None) or (cf is not None and ca is not None and cf["whole"] == ca["whole"] and cf["win"] == ca["win"])
    if held:
        res["share_all"] = {k: float(np.mean(decode(q) == i)) for i, k in enumerate(CODES)} if q else None
        res["ok_share"] = q["ok_share"] if q else None
        res["f0"] = q["f0"] if q else None
        return res
    if q is None:
        return {**res, "error": "quality None"}
    st0 = decode(q)
    res["f0"], res["mains_checked"], res["share_all"] = q["f0"], q["mains_checked"], {k: float(np.mean(st0 == i)) for i, k in enumerate(CODES)}
    res["ok_share"] = q["ok_share"]
    # A2: injection
    rng = np.random.default_rng(145)
    names = q["channels"]
    idx = {c: i for i, c in enumerate(ch)}
    dur = x.shape[1] / fs
    nb, bs = q["n_bins"], q["bin_s"]
    chans = list(rng.permutation(names)[: len(FAULTS)])
    starts = sorted(rng.uniform(0, max(1.0, dur - 100), len(FAULTS)))
    # keep spans disjoint
    starts = [min(dur - 100, s0 + 110 * k) for k, s0 in enumerate(starts)] if dur > 600 else starts
    y = x.copy()
    inj = []
    for kind, c, t0 in zip(FAULTS, chans, starts):
        a, b = int(t0 * fs), int((t0 + 100) * fs)
        i = idx[c]
        t = np.arange(b - a) / fs
        if kind == "flat":
            y[i, a:b] = 0.1 * rng.standard_normal(b - a)
        elif kind == "missing":
            y[i, a:b] = np.nan
        elif kind == "artefact":
            y[i, a:b] += 2.5 * q["art_thr_uv"] * np.sin(2 * np.pi * 2 * t)
        elif kind == "mains":
            f0 = mains_true if mains_true * 2 + 10 < fs else None
            if f0:
                y[i, a:b] += 5 * np.sin(2 * np.pi * f0 * t)
        else:
            if fs >= 100:
                y[i, a:b] += sosfiltfilt(butter(4, [30, 45], "band", fs=fs, output="sos"), rng.standard_normal(b - a)) * 25
        inj.append((kind, c, float(t0)))
    q2 = quality_map(y, ch, fs)
    st1 = decode(q2)
    det = {}
    for kind, c, t0 in inj:
        ci = names.index(c)
        b0, b1 = int(np.ceil(t0 / bs)), int(np.floor((t0 + 100) / bs))
        cells = np.arange(b0, b1)
        base_ok = st0[ci, cells] == 0
        hit = st1[ci, cells] == CODES.index(kind)
        det[kind] = {"cells": int(base_ok.sum()), "hit": int((hit & base_ok).sum())}
    res["inject"] = det
    # B: connectivity
    r = cell_connectivity(x, ch, fs)
    if r is None:
        res["conn"] = None
        return res
    lag, iu, cells = pair_vals(r, 0)
    msc, _, _ = pair_vals(r, 1)
    pos = {p: k for k, p in enumerate(iu)}
    ix = {c: i for i, c in enumerate(cells)}

    def sel(m, pairs):
        v = []
        for a, b in pairs:
            for side in ("L", "R"):
                if (a, side) in ix and (b, side) in ix:
                    i, j = sorted((ix[(a, side)], ix[(b, side)]))
                    v.append(m[pos[(i, j)]])
        return float(np.mean(v)) if v else None

    near = [("frontal", "central"), ("central", "parietal"), ("parietal", "occipital")]
    far = [("frontal", "parietal"), ("frontal", "occipital"), ("central", "occipital")]
    z = x.copy()
    for i in range(z.shape[0]):
        z[i] = np.roll(z[i], int(rng.integers(int(60 * fs), max(int(60 * fs) + 1, z.shape[1] - int(60 * fs)))))
    rs = cell_connectivity(z, ch, fs)
    res["conn"] = {"lag_mean": float(lag.mean()), "msc_mean": float(msc.mean()), "msc_near": sel(msc, near), "msc_far": sel(msc, far),
                   "n_seg_whole": r["n_seg_whole"], "surr_lag": None, "surr_msc": None}
    if rs is not None:
        sl, _, _ = pair_vals(rs, 0)
        sm, _, _ = pair_vals(rs, 1)
        res["conn"].update(surr_lag=float(sl.mean()), surr_msc=float(sm.mean()), surr_n_seg=rs["n_seg_whole"])
    return res


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for db, name, p in records():
        cp = CACHE / (name.replace("/", "_") + ".json")
        if cp.exists():
            out.append(json.loads(cp.read_text()))
            continue
        try:
            r = one(db, name, p)
        except Exception as exc:  # noqa: BLE001
            r = {"db": db, "record": name, "error": repr(exc)}
        cp.write_text(json.dumps(r))
        out.append(r)
        print(name, "done", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
