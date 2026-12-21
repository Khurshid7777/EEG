"""Increment 147 (docs/preregistration_increment147.md): f0 only when mains is detected; real-data re-check."""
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
OUT = ROOT / "docs/increment147_analysis.json"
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
    # A2: injection, 3 per kind (increment 147): 15 slots, one span per slot, random channel
    rng = np.random.default_rng(147)
    names = q["channels"]
    idx = {c: i for i, c in enumerate(ch)}
    dur = x.shape[1] / fs
    bs = q["bin_s"]
    kinds = [k for k in FAULTS for _ in range(3)]
    kinds = [kinds[i] for i in rng.permutation(len(kinds))]
    slot = dur / len(kinds)
    y = x.copy()
    inj = []
    for n_, kind in enumerate(kinds):
        c = str(rng.choice(names))
        t0 = n_ * slot + float(rng.uniform(0, max(0.0, slot - 100)))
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
            if mains_true * 2 + 10 < fs:
                y[i, a:b] += 5 * np.sin(2 * np.pi * mains_true * t)
        elif fs >= 100:
            y[i, a:b] += sosfiltfilt(butter(4, [30, 45], "band", fs=fs, output="sos"), rng.standard_normal(b - a)) * 25
        inj.append((kind, c, float(t0)))
    q2 = quality_map(y, ch, fs)
    st1 = decode(q2)
    det = {k: {"cells": 0, "hit": 0} for k in FAULTS}
    for kind, c, t0 in inj:
        ci = names.index(c)
        cells = np.arange(int(np.ceil(t0 / bs)), int(np.floor((t0 + 100) / bs)))
        base_ok = st0[ci, cells] == 0
        hit = st1[ci, cells] == CODES.index(kind)
        det[kind]["cells"] += int(base_ok.sum())
        det[kind]["hit"] += int((hit & base_ok).sum())
    res["inject"] = det
    res["f0_injected"] = q2["f0"]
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
