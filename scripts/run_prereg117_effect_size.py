"""Increment 117 (pre-registered: docs/preregistration_increment117.md): EC->EO effect size by lab. OFFLINE.

    PYTHONPATH=src:scripts python scripts/run_prereg117_effect_size.py assess COGBCI.jsonl DS004148.jsonl DS004902.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg116_local_calibration as r116  # noqa: E402

CELLS = r115.CELLS
B, SEED = 2000, 0


def d_by_person(rows, variant=None):
    per = {}
    for r in rows:
        if r.get("kind") != "C" or not r.get("cells"):
            continue
        if variant is not None and r.get("variant", "full") != variant:
            continue
        by = {r113.key(c): c["d_log10"] for c in r["cells"]}
        if any(k not in by for k in CELLS):
            continue
        per.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(float(np.mean([by[k] for k in CELLS])))
    return {p: float(np.mean(v)) for p, v in per.items()}


def msw_by_person(rows, variant=None):
    """person -> mean over the 4 cells of within-person variance across 3 sessions (ddof=1)."""
    S, _ = r113.sessions(rows, variant)
    out = {}
    for p in r116.eligible(S):
        out[p] = float(np.mean([np.var([S[p][s][k] for s in S[p]], ddof=1) for k in CELLS]))
    return out


def lab_stats(d, msw):
    dv, mv = np.array(list(d.values())), np.array(list(msw.values()))
    sdw = float(np.sqrt(mv.mean()))
    return {"n_C": len(dv), "n_N": len(mv), "mean_D": float(dv.mean()), "sd_D": float(dv.std(ddof=1)), "SD_w": sdw,
            "E": float(abs(dv.mean()) / (np.sqrt(2) * sdw)), "dz": float(dv.mean() / dv.std(ddof=1))}


def boot_lab(d, msw, rng):
    dv, mv = np.array(list(d.values())), np.array(list(msw.values()))
    di, mi = rng.integers(0, len(dv), len(dv)), rng.integers(0, len(mv), len(mv))
    return lab_stats({i: x for i, x in enumerate(dv[di])}, {i: x for i, x in enumerate(mv[mi])})


def ci(a):
    return [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]


def assess(cog, d148, d902):
    labs = {"COG-BCI": (d_by_person(cog), msw_by_person(cog)),
            "ds004148_60s": (d_by_person(d148, "s60"), msw_by_person(d148, "s60"))}
    res = {k: {a: round(b, 4) if isinstance(b, float) else b for a, b in lab_stats(*v).items()} for k, v in labs.items()}
    rng = np.random.default_rng(SEED)
    bs = {k: [boot_lab(*v, rng) for _ in range(B)] for k, v in labs.items()}
    ratio = lambda f: [f(a) / f(b) for a, b in zip(bs["COG-BCI"], bs["ds004148_60s"])]  # noqa: E731
    point = lambda f: f(res["COG-BCI"]) / f(res["ds004148_60s"])  # noqa: E731
    for name, key in (("R1_mean_D", "mean_D"), ("R2_SD_w", "SD_w"), ("R3_E_standardized", "E")):
        res[name] = {"point": round(float(point(lambda r: r[key])), 3), "ci95": ci(ratio(lambda r: r[key]))}
    for k in labs:
        res[k]["ci_mean_D"] = ci([s["mean_D"] for s in bs[k]])
        res[k]["ci_E"] = ci([s["E"] for s in bs[k]])
        res[k]["ci_dz"] = ci([s["dz"] for s in bs[k]])
    lo, hi = res["R3_E_standardized"]["ci95"]
    res["conclusion"] = ("effect_weaker_in_COG" if hi < 0.75 else "effect_comparable" if lo >= 0.75 and hi <= 1.33 else "not_distinguishable")
    # E5: ds004902 (300 s) vs ds004148 full
    full = (d_by_person(d148, "full"), msw_by_person(d148, "full"))
    s148 = lab_stats(*full)
    d9 = d_by_person(d902, "full")
    sd9 = s148["SD_w"]
    dv = np.array(list(d9.values()))
    res["E5_300s"] = {"ds004148_full": {a: round(b, 4) if isinstance(b, float) else b for a, b in s148.items()},
                      "ds004902": {"n_C": len(dv), "mean_D": round(float(dv.mean()), 4), "E_with_ds004148_full_SDw": round(float(abs(dv.mean()) / (np.sqrt(2) * sd9)), 4)}}
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]))
    Path(sys.argv[5]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
