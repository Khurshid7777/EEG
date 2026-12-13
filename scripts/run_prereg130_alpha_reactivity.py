"""Increment 130 (pre-registered: docs/preregistration_increment130.md): posterior alpha reactivity (alpha drop on eye opening) as a physiological check.

PA = mean over occipital+parietal, L/R of d(alpha) (log10); flag "alpha drop": -PA >= THETA_PA.

    PYTHONPATH=src:scripts python scripts/run_prereg130_alpha_reactivity.py fit D148.jsonl
    PYTHONPATH=src:scripts python scripts/run_prereg130_alpha_reactivity.py assess COG.jsonl D148.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg124_asymmetry_between as r124  # noqa: E402

THETA_PA = 0.292   # 95th percentile of -PA over ds004148 s60 N_EC pairs of odd-numbered participants (90 pairs; fit step, fixed in the document before any test set was assessed)
KEYS = [(g, s, "alpha") for g in ("occipital", "parietal") for s in "LR"]


def drop(cells):
    by = {(c["region"], c["side"], c["band"]): c["d_log10"] for c in cells}
    return float(-np.mean([by[k] for k in KEYS])) if all(k in by for k in KEYS) else None


def values(rows, kind):
    return [v for r in rows if r.get("kind") == kind and r.get("cells") for v in [drop(r["cells"])] if v is not None]


def rates(rows, kind, thr):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        v = drop(r["cells"])
        if v is not None:
            per.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(v >= thr)
    return {s: float(np.mean(x)) for s, x in per.items()}


def fit(d148):
    v = [x for r in r124.s60(d148) if r.get("kind") == "N_EC" and r.get("cells") and r124.sub_of(r) % 2 == 1 for x in [drop(r["cells"])] if x is not None]
    return round(float(np.percentile(v, 95)), 3), len(v)


def assess(cog, d148, thr=None):
    thr = THETA_PA if thr is None else thr
    even = [r for r in r124.s60(d148) if r124.sub_of(r) % 2 == 0]
    res = {"threshold": thr}
    res["C1"] = r115.block(rates(cog, "N_EC", thr), "coverage", 0.90, 0.95)
    res["C2"] = r115.block(rates(even, "N_EC", thr), "coverage", 0.90, 0.95)
    res["S1"] = r115.block(rates(cog, "C", thr), "sens", 0.60, 0.80, 12)
    res["S2"] = r115.block(rates(even, "C", thr), "sens", 0.60, 0.80, 12)
    desc = {}
    for name, rows, kind in (("COG_N_EC", cog, "N_EC"), ("COG_EC_to_EO", cog, "C"), ("ds004148_even_N_EC", even, "N_EC"), ("ds004148_even_EC_to_EO", even, "C")):
        v = values(rows, kind)
        desc[name] = {"n": len(v), "median_drop": round(float(np.median(v)), 3) if v else None, "p5": round(float(np.percentile(v, 5)), 3) if v else None,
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
        res = assess(rd(sys.argv[2]), rd(sys.argv[3]))
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
