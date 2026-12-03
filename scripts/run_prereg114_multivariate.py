"""Increment 114 (pre-registered: docs/preregistration_increment114.md): multivariate difference of two records relative to the between-session
covariance of healthy adults (Mahalanobis-type T over the 10 alpha cells).  OFFLINE on the stored pair files of increments 111-112.

    PYTHONPATH=src:scripts python scripts/run_prereg114_multivariate.py assess COGBCI.jsonl DS004148.jsonl DS004902.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, f

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cogbci_prereg111 as r111  # noqa: E402
import run_prereg113_between_session as r113  # noqa: E402

REG = ["frontal", "central", "temporal", "parietal", "occipital"]
ALPHA = [(g, s, "alpha") for g in REG for s in "LR"]
BANDS = ["delta", "theta", "alpha", "beta", "sigma"]
ALL = [(g, s, b) for g in REG for s in "LR" for b in BANDS]
POST = r111.POST
LAMBDA = 0.2


def vec_alpha(cells, field="d_log10"):
    m = {r113.key(c): c[field] for c in cells}
    return np.array([m[k] for k in ALPHA]) if all(k in m for k in ALPHA) else None


def vec_bands(cells):
    m = {r113.key(c): c["d_log10"] for c in cells}
    if not all(k in m for k in ALL):
        return None
    return np.array([np.mean([m[(g, s, b)] for g in REG for s in "LR"]) for b in BANDS])


def vec_all(cells):
    m = {r113.key(c): c["d_log10"] for c in cells}
    return np.array([m[k] for k in ALL]) if all(k in m for k in ALL) else None


def within_cov(S, keys, shrink=0.0):
    """Pooled within-person covariance across sessions (persons with all 3 sessions and all keys); returns (S_w, nu, n)."""
    X = []
    for p, d in S.items():
        if len(d) == 3 and all(all(k in d[s] for k in keys) for s in d):
            X.append(np.array([[d[s][k] for k in keys] for s in sorted(d)]))        # 3 x p
    if len(X) < 8:
        return None, 0, len(X)
    m = X[0].shape[0]
    scat = sum((x - x.mean(axis=0)).T @ (x - x.mean(axis=0)) for x in X)
    nu = len(X) * (m - 1)
    S_w = scat / nu
    if shrink:
        S_w = (1 - shrink) * S_w + shrink * np.diag(np.diag(S_w))
    return S_w, nu, len(X)


def threshold(p, nu):
    """Hotelling-type 95 % threshold for T = d' S_w^-1 d / 2 with S_w estimated on nu degrees of freedom."""
    return float(p * nu / (nu - p + 1) * f.ppf(0.95, p, nu - p + 1))


def tstat(d, S_w):
    return float(d @ np.linalg.solve(S_w, d) / 2.0)


def pair_T(rows, kind, vec, S_w, thr, subs=None, variant=None):
    """Per participant: fraction of pairs with T > thr (and the raw T values)."""
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        if variant is not None and r.get("variant", "full") != variant:
            continue
        sub = int(str(r["sub"]).split("-")[-1])
        if subs is not None and sub not in subs:
            continue
        v = vec(r["cells"])
        if v is None:
            continue
        per.setdefault(sub, []).append(tstat(v, S_w) > thr)
    return {s: float(np.mean(x)) for s, x in per.items()}


def block(per_exceed, kind, lo, pt, min_n=1):
    if len(per_exceed) < min_n:
        return {"n_participants": len(per_exceed), "evaluable": False}
    vals = {s: (1 - x) if kind == "coverage" else x for s, x in per_exceed.items()}
    m, ci = r111.boot_mean(vals.values())
    return {"n_participants": len(vals), "mean": round(m, 3), "ci95": ci, "evaluable": True, "ok": bool(m >= pt and ci[0] >= lo)}


def assess(cog, d148, d902):
    res = {}
    S60, bad = r113.sessions(d148, "s60")
    Sfull, badf = r113.sessions(d148, "full")
    res["integrity"] = {"ds004148_s60": bad, "ds004148_full": badf}
    Sw, nu, n = within_cov(S60, ALPHA)
    thr = threshold(len(ALPHA), nu)
    res["derivation_60s"] = {"n_persons": n, "nu": nu, "threshold_T": round(thr, 3), "eig": [round(float(x), 4) for x in np.linalg.eigvalsh(Sw)[::-1]]}
    res["M1"] = block(pair_T(cog, "N_EC", vec_alpha, Sw, thr), "coverage", 0.85, 0.90)
    res["M2"] = block(pair_T(cog, "C", vec_alpha, Sw, thr), "sens", 0.70, 0.80, min_n=12)
    # M3 descriptive
    desc = {}
    S5 = {}
    for p, dd in S60.items():
        if all(all(k in dd[s] for k in ALL) for s in dd):
            S5[p] = {s: {(b,): float(np.mean([dd[s][(g, sd, b)] for g in REG for sd in "LR"])) for b in BANDS} for s in dd}
    keys5 = [(b,) for b in BANDS]
    Sw5, nu5, n5 = within_cov(S5, keys5)
    if Sw5 is not None:
        t5 = threshold(5, nu5)
        desc["V2_bands5"] = {"threshold": round(t5, 3),
                             "coverage": block(pair_T(cog, "N_EC", vec_bands, Sw5, t5), "coverage", 0.85, 0.90),
                             "sensitivity": block(pair_T(cog, "C", vec_bands, Sw5, t5), "sens", 0.70, 0.80, min_n=12)}
    Sw50, nu50, n50 = within_cov(S60, ALL, shrink=LAMBDA)
    if Sw50 is not None:
        t50 = float(chi2.ppf(0.95, 50))
        desc["V3_all50_shrunk"] = {"threshold": round(t50, 3),
                                   "coverage": block(pair_T(cog, "N_EC", vec_all, Sw50, t50), "coverage", 0.85, 0.90),
                                   "sensitivity": block(pair_T(cog, "C", vec_all, Sw50, t50), "sens", 0.70, 0.80, min_n=12)}
    # univariate RCI comparison at pair level (any posterior alpha cell beyond +-RCI)
    V60 = r113.variability(S60)
    def any_rci(rows, kind):
        per = {}
        for r in rows:
            if r.get("kind") != kind or not r.get("cells"):
                continue
            sub = int(str(r["sub"]).split("-")[-1])
            hit = any(abs(c["d_log10"]) > V60[r113.key(c)]["rci"] for c in r["cells"] if c["region"] in POST and c["band"] == "alpha" and r113.key(c) in V60)
            per.setdefault(sub, []).append(hit)
        return round(float(np.mean([np.mean(v) for v in per.values()])), 3) if per else None
    desc["any_posterior_alpha_cell_beyond_RCI"] = {"N_EC": any_rci(cog, "N_EC"), "C": any_rci(cog, "C")}
    ev = {}
    for r in cog:
        if r.get("kind") == "C" and r.get("cells"):
            v = vec_alpha(r["cells"])
            if v is not None:
                ev.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(float(np.mean([x for x, k in zip(v, ALPHA) if k[0] in POST]) < 0))
    desc["C_posterior_alpha_mean_d_negative"] = round(float(np.mean([np.mean(v) for v in ev.values()])), 3) if ev else None
    res["M3"] = desc
    # 300 s
    odd = {p: d for p, d in Sfull.items() if p % 2 == 1}
    Swo, nuo, no = within_cov(odd, ALPHA)
    even = {p for p in Sfull if p % 2 == 0}
    thr_o = threshold(len(ALPHA), nuo)
    res["derivation_300s_odd"] = {"n_persons": no, "nu": nuo, "threshold_T": round(thr_o, 3)}
    res["M4"] = block(pair_T(d148, "N_EC", vec_alpha, Swo, thr_o, subs=even, variant="full"), "coverage", 0.85, 0.90)
    res["M5"] = block(pair_T(d148, "C", vec_alpha, Swo, thr_o, subs=even, variant="full"), "sens", 0.70, 0.80, min_n=12)
    Swf, nuf, nf = within_cov(Sfull, ALPHA)
    thr_f = threshold(len(ALPHA), nuf)
    res["derivation_300s_all"] = {"n_persons": nf, "nu": nuf, "threshold_T": round(thr_f, 3)}
    res["M6"] = block(pair_T(d902, "C", vec_alpha, Swf, thr_f, variant="full"), "sens", 0.70, 0.80, min_n=12)
    ok = lambda k: res[k].get("evaluable", True) and res[k].get("ok", False)  # noqa: E731
    res["decision_60s"] = "multivariate_flag" if ok("M1") and ok("M2") else "scale_only" if ok("M1") else "not_introduced"
    res["decision_300s"] = "multivariate_flag_300s" if ok("M4") and ok("M5") and ok("M6") else "not_introduced"
    res["covariance_60s"] = {"keys": ["|".join(k) for k in ALPHA], "S_w": np.round(Sw, 6).tolist()}
    res["covariance_300s"] = {"keys": ["|".join(k) for k in ALPHA], "S_w": np.round(Swf, 6).tolist()}
    return res


if __name__ == "__main__":
    rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
    res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]))
    Path(sys.argv[5]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("covariance")}, indent=1, ensure_ascii=False))
