"""Increment 113 (pre-registered: docs/preregistration_increment113.md): between-session SD / ICC / RCI of healthy adults, derived on ds004148,
checked on COG-BCI.  Works OFFLINE on the stored pair files of increments 111-112 (cell values a, b of N_EC / C pairs).

    PYTHONPATH=src:scripts python scripts/run_prereg113_between_session.py assess COGBCI.jsonl DS004148.jsonl OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cogbci_prereg111 as r111  # noqa: E402

POST = r111.POST
Z = 1.96 * np.sqrt(2.0)


def key(c):
    return (c["region"], c["side"], c["band"])


def sessions(rows, variant=None):
    """participant -> session -> key -> value, rebuilt from N_EC pairs (a = session i, b = session j); returns also integrity violations."""
    S, bad = {}, 0
    for r in rows:
        if r.get("kind") != "N_EC" or not r.get("cells"):
            continue
        if variant is not None and r.get("variant", "full") != variant:
            continue
        sub = int(str(r["sub"]).split("-")[-1])
        for ses, fld in ((r["i"], "a"), (r["j"], "b")):
            D = S.setdefault(sub, {}).setdefault(ses, {})
            for c in r["cells"]:
                k = key(c)
                if k in D and abs(D[k] - c[fld]) > 1e-9:
                    bad += 1
                D[k] = c[fld]
    return S, bad


def variability(S, min_sessions=3):
    """Per key: pooled within-person SD (ddof=1 over sessions), ICC(1,1), n persons; only persons with all ``min_sessions`` sessions."""
    keys = sorted({k for d in S.values() for s in d.values() for k in s})
    out = {}
    for k in keys:
        X = [[S[p][s][k] for s in sorted(S[p]) if k in S[p][s]] for p in S]
        X = [x for x in X if len(x) == min_sessions]
        if len(X) < 8:
            continue
        X = np.array(X)                                  # persons x sessions
        n, m = X.shape
        msw = float(np.mean(X.var(axis=1, ddof=1)))
        msb = float(m * X.mean(axis=1).var(ddof=1))
        icc = (msb - msw) / (msb + (m - 1) * msw) if (msb + (m - 1) * msw) > 0 else float("nan")
        out[k] = {"sd_w": float(np.sqrt(msw)), "icc": float(icc), "n": int(n), "rci": float(Z * np.sqrt(msw))}
    return out


def coverage(rows, V, subs=None, variant=None):
    """Per participant mean fraction of keys with |d| <= RCI over N_EC pairs."""
    per = {}
    for r in rows:
        if r.get("kind") != "N_EC" or not r.get("cells"):
            continue
        if variant is not None and r.get("variant", "full") != variant:
            continue
        sub = int(str(r["sub"]).split("-")[-1])
        if subs is not None and sub not in subs:
            continue
        v = [abs(c["d_log10"]) <= V[key(c)]["rci"] for c in r["cells"] if key(c) in V]
        if v:
            per.setdefault(sub, []).append(float(np.mean(v)))
    return {s: float(np.mean(v)) for s, v in per.items()}


def sensitivity(rows, V, subs=None, variant=None):
    per = {}
    for r in rows:
        if r.get("kind") != "C" or not r.get("cells"):
            continue
        if variant is not None and r.get("variant", "full") != variant:
            continue
        sub = int(str(r["sub"]).split("-")[-1])
        if subs is not None and sub not in subs:
            continue
        v = [(c["d_log10"] < 0 and abs(c["d_log10"]) > V[key(c)]["rci"]) for c in r["cells"]
             if c["region"] in POST and c["band"] == "alpha" and key(c) in V]
        if v:
            per.setdefault(sub, []).append(float(np.mean(v)))
    return {s: float(np.mean(v)) for s, v in per.items()}


def ci_block(per, lo_thr, pt_thr, min_n=1):
    if len(per) < min_n:
        return {"n_participants": len(per), "evaluable": False}
    m, ci = r111.boot_mean(per.values())
    return {"n_participants": len(per), "mean": round(m, 3), "ci95": ci, "evaluable": True, "ok": bool(m >= pt_thr and ci[0] >= lo_thr)}


def assess(cog_rows, ds_rows):
    res = {}
    S148, bad148 = sessions(ds_rows, "s60")
    V60 = variability(S148)
    Sc, badc = sessions(cog_rows)
    Vc = variability(Sc)
    res["integrity"] = {"inconsistent_session_values_ds004148": bad148, "inconsistent_session_values_cogbci": badc}
    res["R1"] = ci_block(coverage(cog_rows, V60), 0.85, 0.90)
    res["R2"] = ci_block(sensitivity(cog_rows, V60), 0.70, 0.80, min_n=12)
    # R3 descriptive
    ratios = [Vc[k]["sd_w"] / V60[k]["sd_w"] for k in Vc if k in V60 and V60[k]["sd_w"] > 0]
    by_band = {}
    for k, v in V60.items():
        by_band.setdefault(k[2], []).append(v["icc"])
    res["R3"] = {"n_keys_ds004148": len(V60), "n_keys_cogbci": len(Vc),
                 "sd_ratio_cogbci_over_ds004148": {"median": round(float(np.median(ratios)), 3), "p10": round(float(np.percentile(ratios, 10)), 3),
                                                  "p90": round(float(np.percentile(ratios, 90)), 3)} if ratios else None,
                 "icc_median_by_band": {b: round(float(np.median(v)), 3) for b, v in by_band.items()},
                 "sd_w_median_by_band": {b: round(float(np.median([V60[k]["sd_w"] for k in V60 if k[2] == b])), 3) for b in by_band}}
    # R4/R5 internal, 300 s: odd derive, even test
    Sf, _ = sessions(ds_rows, "full")
    odd = {p: s for p, s in Sf.items() if p % 2 == 1}
    Vo = variability(odd)
    even = {p for p in Sf if p % 2 == 0}
    res["R4"] = ci_block(coverage(ds_rows, Vo, subs=even, variant="full"), 0.85, 0.90)
    res["R5"] = ci_block(sensitivity(ds_rows, Vo, subs=even, variant="full"), 0.70, 0.80, min_n=12)
    ok = lambda k: res[k].get("evaluable", True) and res[k].get("ok", False)  # noqa: E731
    res["decision"] = ("reliable_change_reference" if ok("R1") and ok("R2") else "variability_band_only" if ok("R1") else "no_reference")
    res["table_ds004148_60s"] = {"|".join(k): {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in V60.items()}
    return res


if __name__ == "__main__":
    cog = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
    ds = [json.loads(l) for l in Path(sys.argv[3]).read_text().splitlines()]
    res = assess(cog, ds)
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "table_ds004148_60s"}, indent=1, ensure_ascii=False))
