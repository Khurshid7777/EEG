"""Increment 115 (pre-registered: docs/preregistration_increment115.md): max over the 4 posterior alpha cells of |d|/(sqrt2*SD_w), Sidak threshold.
OFFLINE on stored pair files of increments 111-112.

    PYTHONPATH=src:scripts python scripts/run_prereg115_posterior_max.py assess COGBCI.jsonl DS004148.jsonl DS004902.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cogbci_prereg111 as r111  # noqa: E402
import run_prereg113_between_session as r113  # noqa: E402

CELLS = [(g, s, "alpha") for g in ("occipital", "parietal") for s in "LR"]
K = len(CELLS)
ZSTAR = float(norm.ppf((1 + 0.95 ** (1.0 / K)) / 2))     # Sidak, fixed in advance (2.491)
R2 = float(np.sqrt(2.0))


def zvec(cells, sd):
    """z_c = |d_c| / (sqrt2 * SD_w,c) for the 4 cells; None if any cell is missing. Also returns signed d/(sqrt2*SD)."""
    by = {r113.key(c): c["d_log10"] for c in cells}
    if any(k not in by or k not in sd for k in CELLS):
        return None
    return np.array([by[k] / (R2 * sd[k]) for k in CELLS])


def per_participant(rows, kind, sd, stat, subs=None, variant=None):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        if variant is not None and r.get("variant", "full") != variant:
            continue
        sub = int(str(r["sub"]).split("-")[-1])
        if subs is not None and sub not in subs:
            continue
        z = zvec(r["cells"], sd)
        if z is None:
            continue
        per.setdefault(sub, []).append(stat(z))
    return per


def flag_rate(per, thr):
    return {s: float(np.mean([v > thr for v in x])) for s, x in per.items()}


def block(rates, kind, lo, pt, min_n=1):
    if len(rates) < min_n:
        return {"n_participants": len(rates), "evaluable": False}
    vals = {s: (1 - x) if kind == "coverage" else x for s, x in rates.items()}
    m, ci = r111.boot_mean(vals.values())
    return {"n_participants": len(vals), "mean": round(m, 3), "ci95": ci, "evaluable": True, "ok": bool(m >= pt and ci[0] >= lo)}


def sd_from(S, persons=None):
    S = {p: d for p, d in S.items() if persons is None or p in persons}
    return {k: v["sd_w"] for k, v in r113.variability(S).items() if k in CELLS}


def assess(cog, d148, d902):
    res = {"zstar": round(ZSTAR, 4), "k": K}
    S60, b1 = r113.sessions(d148, "s60")
    Sfull, b2 = r113.sessions(d148, "full")
    res["integrity"] = {"ds004148_s60": b1, "ds004148_full": b2}
    zmax = lambda z: float(np.max(np.abs(z)))  # noqa: E731
    sd_all = sd_from(S60)
    res["sd_w_60s_all"] = {"|".join(k): round(v, 4) for k, v in sd_all.items()}
    odd60 = {p for p in S60 if p % 2 == 1}
    even60 = {p for p in S60 if p % 2 == 0}
    sd_odd = sd_from(S60, odd60)
    oddf = {p for p in Sfull if p % 2 == 1}
    evenf = {p for p in Sfull if p % 2 == 0}
    sd_oddf = sd_from(Sfull, oddf)
    sd_allf = sd_from(Sfull)
    ev = lambda per, thr, kind, lo, pt, mn=1: block(flag_rate(per, thr), kind, lo, pt, mn)  # noqa: E731
    res["Z1"] = ev(per_participant(cog, "N_EC", sd_all, zmax), ZSTAR, "coverage", 0.85, 0.90)
    res["Z2"] = ev(per_participant(cog, "C", sd_all, zmax), ZSTAR, "sens", 0.55, 0.70, 12)
    res["Z3"] = ev(per_participant(d148, "N_EC", sd_odd, zmax, even60, "s60"), ZSTAR, "coverage", 0.85, 0.90)
    res["Z4"] = ev(per_participant(d148, "C", sd_odd, zmax, even60, "s60"), ZSTAR, "sens", 0.55, 0.70, 12)
    res["Z5"] = ev(per_participant(d148, "N_EC", sd_oddf, zmax, evenf, "full"), ZSTAR, "coverage", 0.85, 0.90)
    res["Z6"] = ev(per_participant(d148, "C", sd_oddf, zmax, evenf, "full"), ZSTAR, "sens", 0.55, 0.70, 12)
    res["Z7"] = ev(per_participant(d902, "C", sd_allf, zmax, None, "full"), ZSTAR, "sens", 0.55, 0.70, 12)
    # descriptive
    desc = {}
    nec = per_participant(d148, "N_EC", sd_all, zmax, None, "s60")
    emp = float(np.percentile([v for x in nec.values() for v in x], 95)) if nec else None
    desc["empirical_p95_Zmax_N_EC_ds004148"] = None if emp is None else round(emp, 3)
    for name, thr in (("z_1.96_no_correction", 1.96), ("empirical_p95", emp)):
        if thr is None:
            continue
        desc[name] = {"thr": round(thr, 3),
                      "N_EC_cog_flag": block(flag_rate(per_participant(cog, "N_EC", sd_all, zmax), thr), "sens", 0, 0).get("mean"),
                      "C_cog_flag": block(flag_rate(per_participant(cog, "C", sd_all, zmax), thr), "sens", 0, 0).get("mean")}
    neg = lambda z: float(np.max(-z))  # noqa: E731
    desc["decrease_only_max"] = {"N_EC_cog_flag": block(flag_rate(per_participant(cog, "N_EC", sd_all, neg), ZSTAR), "sens", 0, 0).get("mean"),
                                 "C_cog_flag": block(flag_rate(per_participant(cog, "C", sd_all, neg), ZSTAR), "sens", 0, 0).get("mean")}
    zs = [zvec(r["cells"], sd_all) for r in d148 if r.get("kind") == "N_EC" and r.get("variant") == "s60" and r.get("cells")]
    zs = np.array([z for z in zs if z is not None])
    if len(zs) > 8:
        desc["z_corr_mean_offdiag_N_EC_ds004148"] = round(float(np.mean(np.corrcoef(zs.T)[np.triu_indices(K, 1)])), 3)
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", True) and res[k].get("ok", False)  # noqa: E731
    res["decision_60s"] = "flag_with_caveat" if ok("Z1") and ok("Z2") else "value_only" if ok("Z1") else "not_introduced"
    res["decision_300s"] = "flag_300s_with_caveat" if ok("Z5") and ok("Z6") and ok("Z7") else "not_introduced"
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]))
    Path(sys.argv[5]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
