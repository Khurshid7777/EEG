"""Increment 123 (pre-registered: docs/preregistration_increment123.md): lateralised-shift marker A = max over 5 regions x 4 bands of |d_L - d_R|.

    PYTHONPATH=src:scripts python scripts/run_prereg123_asymmetry.py fit ANPHY.jsonl
    PYTHONPATH=src:scripts python scripts/run_prereg123_asymmetry.py assess COG.jsonl D148.jsonl D5620.jsonl ANPHY.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402

REG = ["frontal", "central", "temporal", "parietal", "occipital"]
BANDS = ["delta", "theta", "alpha", "beta"]
THETA_FIXED = 0.257  # 95th percentile of A over ANPHY N2->N2 pairs (fit step, fixed in the document before any test set was assessed)


def asym(cells):
    by = {r113.key(c): c["d_log10"] for c in cells}
    keys = [(g, b) for g in REG for b in BANDS]
    if any((g, "L", b) not in by or (g, "R", b) not in by for g, b in keys):
        return None
    return float(max(abs(by[(g, "L", b)] - by[(g, "R", b)]) for g, b in keys))


def values(rows, kind):
    return [a for r in rows if r.get("kind") == kind and r.get("cells") for a in [asym(r["cells"])] if a is not None]


def anphy_flat(anphy, kind):
    return [{"sub": r["sub"], "kind": kind, "cells": p["cells"]} for r in anphy for p in r.get("pairs", []) if p["kind"] == kind and p.get("cells")]


def fit(anphy):
    return round(float(np.percentile(values(anphy_flat(anphy, "N2_N2"), "N2_N2"), 95)), 3)


def rates(rows, kind, thr):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        a = asym(r["cells"])
        if a is not None:
            per.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(a >= thr)
    return {s: float(np.mean(v)) for s, v in per.items()}


def assess(cog, d148, d5620, anphy, thr=None):
    d148 = [r for r in d148 if r.get("variant", "s60") == "s60"]   # amendment A1: only 60-s pairs (the file also holds full-length pairs)
    thr = THETA_FIXED if thr is None else thr
    res = {"threshold": thr}
    res["C1"] = r115.block(rates(cog, "N_EC", thr), "coverage", 0.90, 0.95)
    res["C2"] = r115.block(rates(d148, "N_EC", thr), "coverage", 0.90, 0.95)
    res["Sp1"] = r115.block(rates(d5620, "SED", thr), "coverage", 0.70, 0.80, 12)     # diffuse state shift must not look lateralised
    res["Sp2"] = r115.block(rates(anphy_flat(anphy, "W_N3"), "W_N3", thr), "coverage", 0.70, 0.80, 12)
    desc = {}
    for name, rows, kind in (("COG", cog, "N_EC"), ("ds004148", d148, "N_EC"), ("SED", d5620, "SED"), ("W_N3", anphy_flat(anphy, "W_N3"), "W_N3"),
                             ("W_N2", anphy_flat(anphy, "W_N2"), "W_N2"), ("N2_N2", anphy_flat(anphy, "N2_N2"), "N2_N2")):
        v = values(rows, kind)
        desc[name] = {"n": len(v), "median": round(float(np.median(v)), 3) if v else None, "p95": round(float(np.percentile(v, 95)), 3) if v else None}
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    res["usable"] = bool(ok("C1") and ok("C2") and ok("Sp1") and ok("Sp2"))
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    if sys.argv[1] == "fit":
        print(fit(rd(sys.argv[2])))
    else:
        res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]), rd(sys.argv[5]))
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
