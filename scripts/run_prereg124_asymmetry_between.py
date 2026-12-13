"""Increment 124 (pre-registered: docs/preregistration_increment124.md): lateralised-shift marker with the threshold fitted on between-session repeats.

    PYTHONPATH=src:scripts python scripts/run_prereg124_asymmetry_between.py fit D148.jsonl
    PYTHONPATH=src:scripts python scripts/run_prereg124_asymmetry_between.py assess COG.jsonl D148.jsonl D5620.jsonl ANPHY.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg123_asymmetry as r123  # noqa: E402

THETA_B = 0.561  # 95th percentile of A over ds004148 s60 N_EC pairs of odd-numbered participants (fit step, fixed in the document before any test set was assessed)


def sub_of(r):
    return int(str(r["sub"]).split("-")[-1])


def s60(rows):
    return [r for r in rows if r.get("variant", "s60") == "s60"]


def fit(d148):
    v = [a for r in s60(d148) if r.get("kind") == "N_EC" and r.get("cells") and sub_of(r) % 2 == 1 for a in [r123.asym(r["cells"])] if a is not None]
    return round(float(np.percentile(v, 95)), 3), len(v)


def assess(cog, d148, d5620, anphy, thr=None):
    thr = THETA_B if thr is None else thr
    even = [r for r in s60(d148) if sub_of(r) % 2 == 0]
    res = {"threshold": thr}
    res["C1"] = r115.block(r123.rates(cog, "N_EC", thr), "coverage", 0.90, 0.95)
    res["C2"] = r115.block(r123.rates(even, "N_EC", thr), "coverage", 0.90, 0.95)
    res["Sp1"] = r115.block(r123.rates(d5620, "SED", thr), "coverage", 0.70, 0.80, 12)
    res["Sp2"] = r115.block(r123.rates(r123.anphy_flat(anphy, "W_N3"), "W_N3", thr), "coverage", 0.70, 0.80, 12)
    desc = {}
    for name, rows, kind in (("COG", cog, "N_EC"), ("ds004148_even", even, "N_EC"), ("SED", d5620, "SED"), ("W_N3", r123.anphy_flat(anphy, "W_N3"), "W_N3"),
                             ("W_N2", r123.anphy_flat(anphy, "W_N2"), "W_N2"), ("N2_N2", r123.anphy_flat(anphy, "N2_N2"), "N2_N2")):
        v = r123.values(rows, kind)
        desc[name] = {"n": len(v), "median": round(float(np.median(v)), 3) if v else None, "p95": round(float(np.percentile(v, 95)), 3) if v else None,
                      "flag_rate": round(float(np.mean(np.array(v) >= thr)), 3) if v else None}
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    res["usable"] = bool(ok("C1") and ok("C2") and ok("Sp1") and ok("Sp2"))
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    if sys.argv[1] == "fit":
        print(*fit(rd(sys.argv[2])))
    else:
        res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]), rd(sys.argv[5]))
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
