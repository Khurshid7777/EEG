"""Increment 127 (pre-registered: docs/preregistration_increment127.md): informational marker "slowing" (relative slowing index SI >= THETA_S).

SI = mean over the 5 regions x 2 sides of [ (d_delta + d_theta)/2 - (d_alpha + d_beta)/2 ]  (log10 units; > 0: power shifted towards slow bands).

    PYTHONPATH=src:scripts python scripts/run_prereg127_slowing.py fit D148.jsonl
    PYTHONPATH=src:scripts python scripts/run_prereg127_slowing.py assess COG.jsonl D148.jsonl D5620.jsonl ANPHY.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg123_asymmetry as r123  # noqa: E402
import run_prereg124_asymmetry_between as r124  # noqa: E402

THETA_S = 0.272  # 95th percentile of SI over ds004148 s60 N_EC pairs of odd-numbered participants (90 pairs; fit step, fixed in the document before any test set was assessed)
REG = r123.REG


def si(cells):
    by = {(c["region"], c["side"], c["band"]): c["d_log10"] for c in cells}
    keys = [(g, s, b) for g in REG for s in "LR" for b in ("delta", "theta", "alpha", "beta")]
    if any(k not in by for k in keys):
        return None
    return float(np.mean([(by[(g, s, "delta")] + by[(g, s, "theta")]) / 2 - (by[(g, s, "alpha")] + by[(g, s, "beta")]) / 2 for g in REG for s in "LR"]))


def values(rows, kind):
    return [v for r in rows if r.get("kind") == kind and r.get("cells") for v in [si(r["cells"])] if v is not None]


def rates(rows, kind, thr):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        v = si(r["cells"])
        if v is not None:
            per.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(v >= thr)
    return {s: float(np.mean(x)) for s, x in per.items()}


def fit(d148):
    v = [x for r in r124.s60(d148) if r.get("kind") == "N_EC" and r.get("cells") and r124.sub_of(r) % 2 == 1 for x in [si(r["cells"])] if x is not None]
    return round(float(np.percentile(v, 95)), 3), len(v)


def assess(cog, d148, d5620, anphy, thr=None):
    thr = THETA_S if thr is None else thr
    even = [r for r in r124.s60(d148) if r124.sub_of(r) % 2 == 0]
    flat = r123.anphy_flat
    res = {"threshold": thr}
    res["C1"] = r115.block(rates(cog, "N_EC", thr), "coverage", 0.90, 0.95)
    res["C2"] = r115.block(rates(even, "N_EC", thr), "coverage", 0.90, 0.95)
    res["S1"] = r115.block(rates(d5620, "SED", thr), "sens", 0.50, 0.70, 12)
    res["S2"] = r115.block(rates(flat(anphy, "W_N3"), "W_N3", thr), "sens", 0.50, 0.70, 12)
    desc = {}
    for name, rows, kind in (("COG", cog, "N_EC"), ("ds004148_even", even, "N_EC"), ("SED", d5620, "SED"), ("W_N3", flat(anphy, "W_N3"), "W_N3"),
                             ("W_N2", flat(anphy, "W_N2"), "W_N2"), ("N2_N2", flat(anphy, "N2_N2"), "N2_N2")):
        v = values(rows, kind)
        desc[name] = {"n": len(v), "median": round(float(np.median(v)), 3) if v else None, "p95": round(float(np.percentile(v, 95)), 3) if v else None,
                      "flag_rate": round(float(np.mean(np.array(v) >= thr)), 3) if v else None}
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    res["usable"] = bool(ok("C1") and ok("C2") and ok("S1") and ok("S2"))
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    if sys.argv[1] == "fit":
        print(*fit(rd(sys.argv[2])))
    else:
        res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]), rd(sys.argv[5]))
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
