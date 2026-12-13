"""Increment 121 (pre-registered: docs/preregistration_increment121.md): informational marker "delta rise" (mean d over 10 delta cells >= THETA).

    PYTHONPATH=src:scripts python scripts/run_prereg121_delta_marker.py fit ANPHY.jsonl      # prints THETA from ANPHY N2->N2 (already fixed in the document)
    PYTHONPATH=src:scripts python scripts/run_prereg121_delta_marker.py assess COG.jsonl D148.jsonl D5620.jsonl ANPHY.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg119_delta_target as r119  # noqa: E402

DELTA = r119.DELTA
THETA = 0.415   # 95th percentile of the mean delta d over ANPHY N2->N2 pairs (fit step, fixed in the document before any test set was assessed)


def mean_d(cells):
    by = {r113.key(c): c["d_log10"] for c in cells}
    return float(np.mean([by[k] for k in DELTA])) if all(k in by for k in DELTA) else None


def anphy_values(rows, kind):
    return [m for r in rows for p in r.get("pairs", []) if p["kind"] == kind and p.get("cells") for m in [mean_d(p["cells"])] if m is not None]


def fit(anphy):
    return round(float(np.percentile(anphy_values(anphy, "N2_N2"), 95)), 3)


def rates(rows, kind, theta=THETA):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        m = mean_d(r["cells"])
        if m is None:
            continue
        per.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(m >= theta)
    return {s: float(np.mean(v)) for s, v in per.items()}


def assess(cog, d148, d5620, anphy):
    d148 = [r for r in d148 if r.get("variant", "s60") == "s60"]   # amendment A1: only 60-s pairs (the file also holds full-length pairs)
    res = {"theta": THETA}
    res["B1"] = r115.block(rates(cog, "N_EC"), "coverage", 0.90, 0.95)
    res["B2"] = r115.block(rates(d148, "N_EC"), "coverage", 0.90, 0.95)
    res["B3"] = r115.block(rates(d5620, "SED"), "sens", 0.70, 0.80, 12)
    flat = lambda kind: [{"sub": r["sub"], "kind": kind, "cells": p["cells"]} for r in anphy for p in r.get("pairs", []) if p["kind"] == kind and p.get("cells")]  # noqa: E731
    desc = {"anphy_in_sample": {k: r115.block(rates(flat(k), k), "sens", 0, 0).get("mean") for k in ("W_N3", "W_N2", "N2_N2")}}
    for name, rows, kind in (("COG_N_EC", cog, "N_EC"), ("ds004148_N_EC", d148, "N_EC"), ("ds005620_SED", d5620, "SED")):
        v = [m for r in rows if r.get("kind") == kind and r.get("cells") for m in [mean_d(r["cells"])] if m is not None]
        desc[name] = {"n_pairs": len(v), "mean_d": round(float(np.mean(v)), 3) if v else None, "p95_d": round(float(np.percentile(v, 95)), 3) if v else None}
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    res["decision"] = "marker_allowed_after_clinical_review" if ok("B1") and ok("B2") and ok("B3") else "not_introduced"
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    if sys.argv[1] == "fit":
        print(fit(rd(sys.argv[2])))
    else:
        res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]), rd(sys.argv[5]))
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
