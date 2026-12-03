"""Increment 116 (pre-registered: docs/preregistration_increment116.md): local calibration of SD_w from n_cal persons of the same lab.
OFFLINE on stored pair files of increments 111-112.

    PYTHONPATH=src:scripts python scripts/run_prereg116_local_calibration.py assess COGBCI.jsonl DS004148.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cogbci_prereg111 as r111  # noqa: E402
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402

CELLS, K, ZINF = r115.CELLS, r115.K, r115.ZSTAR
Q = (1 + 0.95 ** (1.0 / K)) / 2
R_DRAWS, SEED = 1000, 0


def zstar(nu):
    return float(tdist.ppf(Q, nu))


def sd_local(S, persons):
    """Pooled within-person SD (ddof=1) per cell over persons with exactly 3 sessions containing the cell; None if any cell missing."""
    out = {}
    for k in CELLS:
        X = [[S[p][s][k] for s in sorted(S[p]) if k in S[p][s]] for p in persons]
        X = [x for x in X if len(x) == 3]
        if len(X) < 2:
            return None
        out[k] = float(np.sqrt(np.mean(np.var(np.array(X), axis=1, ddof=1))))
    return out


def eligible(S):
    return sorted(p for p, d in S.items() if len(d) == 3 and all(all(k in d[s] for k in CELLS) for s in d))


def rates(rows, kind, sd, thr, persons, variant=None):
    per = r115.per_participant(rows, kind, sd, lambda z: float(np.max(np.abs(z))), set(persons), variant)
    return r115.flag_rate(per, thr)


def draw_metric(rows, S, pool, n_cal, rng, variant, min_c=8, t_correct=True):
    cal = list(rng.choice(pool, size=n_cal, replace=False))
    sd = sd_local(S, cal)
    if sd is None:
        return None
    thr = zstar(2 * n_cal) if t_correct else ZINF
    evalp = [p for p in {int(str(r["sub"]).split("-")[-1]) for r in rows if r.get("cells")} if p not in cal]
    cov = rates(rows, "N_EC", sd, thr, evalp, variant)
    sen = rates(rows, "C", sd, thr, evalp, variant)
    return (1 - np.mean(list(cov.values())) if cov else None), (np.mean(list(sen.values())) if len(sen) >= min_c else None)


def summarize(vals, pt, lo, min_draws=500):
    v = [x for x in vals if x is not None]
    if len(v) < min_draws:
        return {"n_draws": len(v), "evaluable": False}
    a = np.array(v)
    p = np.percentile(a, [2.5, 97.5])
    m = float(a.mean())
    return {"n_draws": len(v), "mean": round(m, 3), "p2.5": round(float(p[0]), 3), "p97.5": round(float(p[1]), 3), "evaluable": True, "ok": bool(m >= pt and p[0] >= lo)}


def run_lab(rows, variant, n_cal, t_correct=True):
    S, bad = r113.sessions(rows, variant)
    pool = eligible(S)
    rng = np.random.default_rng(SEED)
    res = [draw_metric(rows, S, pool, n_cal, rng, variant, t_correct=t_correct) for _ in range(R_DRAWS)] if len(pool) > n_cal + 2 else []
    cov = [r[0] for r in res if r]
    sen = [r[1] for r in res if r]
    return {"n_pool": len(pool), "integrity": bad,
            "coverage": summarize(cov, 0.90, 0.85), "sensitivity": summarize(sen, 0.70, 0.55)}


def loo(rows, variant):
    S, _ = r113.sessions(rows, variant)
    pool = eligible(S)
    cov, sen = {}, {}
    for p in pool:
        sd = sd_local(S, [q for q in pool if q != p])
        thr = zstar(2 * (len(pool) - 1))
        c = rates(rows, "N_EC", sd, thr, [p], variant)
        if c:
            cov[p] = 1 - c[p]
    for p in {int(str(r["sub"]).split("-")[-1]) for r in rows if r.get("kind") == "C" and r.get("cells")}:
        cal = [q for q in pool if q != p]
        sd = sd_local(S, cal)
        if sd is None:
            continue
        s = rates(rows, "C", sd, zstar(2 * len(cal)), [p], variant)
        if s:
            sen[p] = s[p]
    out = {}
    for name, d in (("coverage", cov), ("sensitivity", sen)):
        if len(d) >= 8:
            m, ci = r111.boot_mean(d.values())
            out[name] = {"n_participants": len(d), "mean": round(m, 3), "ci95": ci}
    return out


def assess(cog, d148):
    res = {}
    labs = {"COG-BCI": (cog, None), "ds004148": (d148, "s60")}
    for name, (rows, var) in labs.items():
        res[name] = {f"n_cal_{n}": run_lab(rows, var, n) for n in (5, 10, 20)}
        res[name]["n_cal_10_no_t_correction"] = run_lab(rows, var, 10, t_correct=False)
        res[name]["leave_one_out"] = loo(rows, var)
    ok = lambda lab, k: res[lab]["n_cal_10"][k].get("evaluable", False) and res[lab]["n_cal_10"][k].get("ok", False)  # noqa: E731
    res["K1"], res["K2"] = res["COG-BCI"]["n_cal_10"]["coverage"], res["COG-BCI"]["n_cal_10"]["sensitivity"]
    res["K3"], res["K4"] = res["ds004148"]["n_cal_10"]["coverage"], res["ds004148"]["n_cal_10"]["sensitivity"]
    cov_ok = ok("COG-BCI", "coverage") and ok("ds004148", "coverage")
    sen_ok = ok("COG-BCI", "sensitivity") and ok("ds004148", "sensitivity")
    res["decision"] = "procedure_with_flag" if cov_ok and sen_ok else "procedure_value_only" if cov_ok else "not_introduced"
    res["min_n_cal_meeting_all"] = next((n for n in (5, 10, 20) if all(res[l][f"n_cal_{n}"][k].get("ok", False) for l in ("COG-BCI", "ds004148") for k in ("coverage", "sensitivity"))), None)
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    res = assess(rd(sys.argv[2]), rd(sys.argv[3]))
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
