"""Increment 122 (pre-registered: docs/preregistration_increment122.md): band-profile markers (theta/alpha/beta rise and drop) with thresholds from ANPHY N2->N2.

    PYTHONPATH=src:scripts python scripts/run_prereg122_band_markers.py fit ANPHY.jsonl
    PYTHONPATH=src:scripts python scripts/run_prereg122_band_markers.py assess COG.jsonl D148.jsonl D5620.jsonl ANPHY.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402

REG = ["frontal", "central", "temporal", "parietal", "occipital"]
# fixed in the document before any test set was assessed: (band, direction) -> threshold on the mean d over the 10 cells of the band
MARKERS = {("theta", "up"): 0.252, ("theta", "down"): -0.121, ("alpha", "up"): 0.332, ("alpha", "down"): -0.175,
           ("beta", "up"): 0.193, ("beta", "down"): -0.216, ("delta", "down"): -0.086}


def mean_band(cells, band):
    by = {r113.key(c): c["d_log10"] for c in cells}
    keys = [(g, s, band) for g in REG for s in "LR"]
    return float(np.mean([by[k] for k in keys])) if all(k in by for k in keys) else None


def hit(m, direction, thr):
    return m >= thr if direction == "up" else m <= thr


def fit(anphy):
    out = {}
    for band in ("delta", "theta", "alpha", "beta"):
        v = [m for r in anphy for p in r.get("pairs", []) if p["kind"] == "N2_N2" and p.get("cells") for m in [mean_band(p["cells"], band)] if m is not None]
        out[band] = {"p5": round(float(np.percentile(v, 5)), 3), "p95": round(float(np.percentile(v, 95)), 3), "n": len(v)}
    return out


def rates(rows, kind, band, direction, thr):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        m = mean_band(r["cells"], band)
        if m is not None:
            per.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(hit(m, direction, thr))
    return {s: float(np.mean(v)) for s, v in per.items()}


def assess(cog, d148, d5620, anphy):
    d148 = [r for r in d148 if r.get("variant", "s60") == "s60"]   # amendment A1: only 60-s pairs (the file also holds full-length pairs)
    res, flat = {"markers": {}}, lambda kind: [{"sub": r["sub"], "kind": kind, "cells": p["cells"]} for r in anphy for p in r.get("pairs", []) if p["kind"] == kind and p.get("cells")]  # noqa: E731
    for (band, d), thr in MARKERS.items():
        key = f"{band}|{d}"
        e = {"threshold": thr,
             "C1": r115.block(rates(cog, "N_EC", band, d, thr), "coverage", 0.90, 0.95),
             "C2": r115.block(rates(d148, "N_EC", band, d, thr), "coverage", 0.90, 0.95),
             "S": r115.block(rates(d5620, "SED", band, d, thr), "sens", 0.30, 0.50, 12),
             "anphy_in_sample": {k: r115.block(rates(flat(k), k, band, d, thr), "sens", 0, 0).get("mean") for k in ("W_N3", "W_N2", "N2_N2")}}
        ok = lambda b: e[b].get("evaluable", False) and e[b].get("ok", False)  # noqa: E731
        e["usable"] = bool(ok("C1") and ok("C2") and ok("S"))
        res["markers"][key] = e
    res["usable"] = sorted(k for k, v in res["markers"].items() if v["usable"])
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    if sys.argv[1] == "fit":
        print(json.dumps(fit(rd(sys.argv[2])), indent=1))
    else:
        res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]), rd(sys.argv[5]))
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps({k: {"thr": v["threshold"], "C1": v["C1"].get("mean"), "C2": v["C2"].get("mean"), "S": v["S"].get("mean"), "usable": v["usable"], "anphy": v["anphy_in_sample"]} for k, v in res["markers"].items()}, indent=1, ensure_ascii=False))
        print("usable:", res["usable"])
