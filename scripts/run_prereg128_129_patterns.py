"""Increments 128 (anterior-posterior delta gradient) and 129 (focality of the shift): pre-registered in docs/preregistration_increment128.md / _129.md.

    PYTHONPATH=src:scripts python scripts/run_prereg128_129_patterns.py fit AP|FOC D148.jsonl
    PYTHONPATH=src:scripts python scripts/run_prereg128_129_patterns.py assess AP|FOC COG.jsonl D148.jsonl D5620.jsonl ANPHY.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg123_asymmetry as r123  # noqa: E402
import run_prereg124_asymmetry_between as r124  # noqa: E402

REG, BANDS = r123.REG, r123.BANDS
THETA = {"AP": 0.251, "FOC": 0.397}   # 95th percentile over ds004148 s60 N_EC pairs of odd-numbered participants (90 pairs each; fit step, fixed in the documents before any test set was assessed)


def _by(cells):
    return {(c["region"], c["side"], c["band"]): c["d_log10"] for c in cells}


def ap(cells):
    """|frontal - occipital| of the mean delta d over both sides (log10)."""
    by = _by(cells)
    ks = [(g, s, "delta") for g in ("frontal", "occipital") for s in "LR"]
    if any(k not in by for k in ks):
        return None
    f = np.mean([by[("frontal", s, "delta")] for s in "LR"])
    o = np.mean([by[("occipital", s, "delta")] for s in "LR"])
    return float(abs(f - o))


def ap_signed(cells):
    by = _by(cells)
    return float(np.mean([by[("frontal", s, "delta")] for s in "LR"]) - np.mean([by[("occipital", s, "delta")] for s in "LR"]))


def foc(cells):
    """max over region x band of |d(region, band; mean of sides) - d(band; mean over all 10 cells)|."""
    by = _by(cells)
    ks = [(g, s, b) for g in REG for s in "LR" for b in BANDS]
    if any(k not in by for k in ks):
        return None
    out = 0.0
    for b in BANDS:
        gm = np.mean([by[(g, s, b)] for g in REG for s in "LR"])
        out = max(out, max(abs(np.mean([by[(g, s, b)] for s in "LR"]) - gm) for g in REG))
    return float(out)


METRIC = {"AP": ap, "FOC": foc}


def values(rows, kind, m):
    return [v for r in rows if r.get("kind") == kind and r.get("cells") for v in [METRIC[m](r["cells"])] if v is not None]


def rates(rows, kind, m, thr):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        v = METRIC[m](r["cells"])
        if v is not None:
            per.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(v >= thr)
    return {s: float(np.mean(x)) for s, x in per.items()}


def fit(d148, m):
    v = [x for r in r124.s60(d148) if r.get("kind") == "N_EC" and r.get("cells") and r124.sub_of(r) % 2 == 1 for x in [METRIC[m](r["cells"])] if x is not None]
    return round(float(np.percentile(v, 95)), 3), len(v)


def assess(m, cog, d148, d5620, anphy, thr=None):
    thr = THETA[m] if thr is None else thr
    even = [r for r in r124.s60(d148) if r124.sub_of(r) % 2 == 0]
    flat = r123.anphy_flat
    res = {"metric": m, "threshold": thr}
    res["C1"] = r115.block(rates(cog, "N_EC", m, thr), "coverage", 0.90, 0.95)
    res["C2"] = r115.block(rates(even, "N_EC", m, thr), "coverage", 0.90, 0.95)
    if m == "FOC":   # focality must NOT fire on diffuse shifts
        res["Sp1"] = r115.block(rates(d5620, "SED", m, thr), "coverage", 0.70, 0.80, 12)
        res["Sp2"] = r115.block(rates(flat(anphy, "W_N3"), "W_N3", m, thr), "coverage", 0.70, 0.80, 12)
        need = ("C1", "C2", "Sp1", "Sp2")
    else:            # AP: frontal predominance of slow waves in deep sleep is expected (physiology)
        res["S2"] = r115.block(rates(flat(anphy, "W_N3"), "W_N3", m, thr), "sens", 0.30, 0.50, 12)
        need = ("C1", "C2", "S2")
    desc = {}
    for name, rows, kind in (("COG", cog, "N_EC"), ("ds004148_even", even, "N_EC"), ("SED", d5620, "SED"), ("W_N3", flat(anphy, "W_N3"), "W_N3"),
                             ("W_N2", flat(anphy, "W_N2"), "W_N2"), ("N2_N2", flat(anphy, "N2_N2"), "N2_N2")):
        v = values(rows, kind, m)
        desc[name] = {"n": len(v), "median": round(float(np.median(v)), 3) if v else None, "p95": round(float(np.percentile(v, 95)), 3) if v else None,
                      "flag_rate": round(float(np.mean(np.array(v) >= thr)), 3) if v else None}
    if m == "AP":   # direction of the gradient in deep sleep (descriptive)
        sg = [ap_signed(r["cells"]) for r in flat(anphy, "W_N3") if METRIC["AP"](r["cells"]) is not None]
        desc["W_N3_frontal_minus_occipital_median"] = round(float(np.median(sg)), 3) if sg else None
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    res["usable"] = bool(all(ok(k) for k in need))
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    if sys.argv[1] == "fit":
        print(*fit(rd(sys.argv[3]), sys.argv[2]))
    else:
        res = assess(sys.argv[2], rd(sys.argv[3]), rd(sys.argv[4]), rd(sys.argv[5]), rd(sys.argv[6]))
        Path(sys.argv[7]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
