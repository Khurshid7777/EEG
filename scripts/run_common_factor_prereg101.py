"""Increment 101 (pre-registered: docs/preregistration_increment101.md): broadband vs alpha-specific common alpha component, ds003775.

    PYTHONPATH=src python scripts/run_common_factor_prereg101.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src python scripts/run_common_factor_prereg101.py assess OUT.jsonl OUT.json
"""
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LOBES = ["frontal", "central", "temporal", "parietal", "occipital"]
MIN_CLEAN = 30


def pc1(X):
    """share of the first principal component and its score time course (cells x windows)."""
    ev, vec = np.linalg.eigh(np.cov(X))
    share = float(ev[-1] / ev.sum())
    score = vec[:, -1] @ (X - X.mean(axis=1, keepdims=True))
    return share, score


def one(path):
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer3_features.regional import REGIONS, regional_series
    try:
        sig = ingest(path)
        ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=4.0)
        names = ser["channels"]
        L = {b: np.asarray(ser["log10_abs"][b], float) for b in ("delta", "theta", "alpha", "beta")}
        nonalpha = np.log10(10 ** L["delta"] + 10 ** L["theta"] + 10 ** L["beta"])
        bad = ser.get("bad_windows_by_channel", {})
        A = L["alpha"].copy()
        for ch, w in bad.items():
            if ch in names and w:
                A[names.index(ch), list(w)] = np.nan
                nonalpha[names.index(ch), list(w)] = np.nan
        ok = np.array([not a for a in ser["artefact"]])
        keys, Xa, Xn = [], [], []
        for lobe in LOBES:
            for side, odd in (("L", 1), ("R", 0)):
                idx = [names.index(c) for c in REGIONS[lobe] if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
                if idx:
                    keys.append((lobe, side)); Xa.append(np.nanmean(A[idx], axis=0)); Xn.append(np.nanmean(nonalpha[idx], axis=0))
        Xa, Xn = np.array(Xa), np.array(Xn)
        keep = ok & np.isfinite(Xa).all(axis=0) & np.isfinite(Xn).all(axis=0)
        if keep.sum() < MIN_CLEAN:
            return {"file": Path(path).name, "excluded": f"clean_windows<{MIN_CLEAN}:{int(keep.sum())}"}
        Xa, Xn = Xa[:, keep], Xn[:, keep]
        N = Xn.mean(axis=0)
        R = np.empty_like(Xa)
        for i in range(Xa.shape[0]):
            b = np.polyfit(N, Xa[i], 1)
            R[i] = Xa[i] - np.polyval(b, N)
        s_orig, score = pc1(Xa)
        s_res, score_r = pc1(R)
        r_N = float(np.corrcoef(score, N)[0, 1])
        ac1 = float(np.corrcoef(score_r[:-1], score_r[1:])[0, 1])
        return {"file": Path(path).name, "n_clean": int(keep.sum()), "pc1_orig": s_orig, "pc1_resid": s_res, "abs_r_score_N": abs(r_N), "ac1_resid_score": ac1}
    except Exception as exc:  # noqa: BLE001
        return {"file": Path(path).name, "excluded": "error:" + repr(exc)[:100]}


def boot(vals, n=2000, seed=0):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


if __name__ == "__main__":
    if sys.argv[1] == "run":
        used = {json.loads(l)["file"] for l in open("docs/increment99_ds003775.jsonl") if "excluded" not in json.loads(l)}
        files = [f for f in sorted(glob.glob("data/openneuro/ds003775/*/ses-t1/eeg/*resteyesc*.edf")) if Path(f).name in used]
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(w) as ex, open(sys.argv[2], "w") as fh:
            for r in ex.map(one, files):
                fh.write(json.dumps(r) + "\n"); fh.flush()
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        ok = [r for r in rows if "excluded" not in r]
        g = lambda k: [r[k] for r in ok]  # noqa: E731
        res = {"n_used": len(ok), "excluded": [r for r in rows if "excluded" in r],
               "H1": {"mean_pc1_resid": round(float(np.mean(g("pc1_resid"))), 3), "ci95": boot(g("pc1_resid")), "mean_pc1_orig": round(float(np.mean(g("pc1_orig"))), 3),
                      "mean_reduction": round(float(np.mean(g("pc1_orig")) - np.mean(g("pc1_resid"))), 3)},
               "H2": {"mean_abs_r": round(float(np.mean(g("abs_r_score_N"))), 3), "ci95": boot(g("abs_r_score_N")),
                      "share_abs_r_gt_0.8": round(float(np.mean(np.array(g("abs_r_score_N")) > 0.8)), 3)},
               "descriptive": {"mean_lag1_autocorr_resid_score": round(float(np.mean(g("ac1_resid_score"))), 3)}}
        res["H1"]["confirmed"] = bool(res["H1"]["mean_pc1_resid"] >= 0.45 and res["H1"]["ci95"][0] >= 0.40)
        res["H2"]["confirmed"] = bool(res["H2"]["mean_abs_r"] <= 0.60 and res["H2"]["ci95"][1] <= 0.65)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
