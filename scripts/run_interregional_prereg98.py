"""Increment 98 (pre-registered: docs/preregistration_increment98.md): global factor and regional specificity of alpha power, ds003775.

    PYTHONPATH=src python scripts/run_interregional_prereg98.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src python scripts/run_interregional_prereg98.py assess OUT.jsonl OUT.json
"""
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LOBES = ["frontal", "central", "temporal", "parietal", "occipital"]
NEAR = {frozenset(p) for p in [("frontal", "central"), ("central", "parietal"), ("parietal", "occipital"), ("temporal", "parietal"),
                               ("temporal", "central"), ("temporal", "occipital")]}
N_PERM, MIN_CLEAN, SHIFT_MIN = 200, 30, 10


def group(k1, k2):
    (l1, s1), (l2, s2) = k1, k2
    if l1 == l2 and s1 != s2:
        return "homologous"
    if s1 == s2:
        if {l1, l2} == {"frontal", "occipital"}:
            return "far"
        if frozenset((l1, l2)) in NEAR:
            return "near"
    return None


def resid_group_r(X, keys):
    Xr = X - X.mean(axis=0, keepdims=True)
    R = np.corrcoef(Xr)
    acc = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            g = group(keys[i], keys[j])
            if g:
                acc.setdefault(g, []).append(np.arctanh(np.clip(R[i, j], -0.999, 0.999)))
    return {g: float(np.tanh(np.mean(v))) for g, v in acc.items()}


def one(path):
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer3_features.regional import REGIONS, regional_series
    try:
        sig = ingest(path)
        ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=4.0)
        names = ser["channels"]
        A = np.asarray(ser["log10_abs"]["alpha"], float).copy()
        for ch, bad in ser.get("bad_windows_by_channel", {}).items():
            if ch in names and bad:
                A[names.index(ch), list(bad)] = np.nan
        ok = [i for i, a in enumerate(ser["artefact"]) if not a]
        if len(ok) < MIN_CLEAN:
            return {"file": Path(path).name, "excluded": f"clean_windows<{MIN_CLEAN}:{len(ok)}"}
        keys, X = [], []
        for lobe in LOBES:
            for side, odd in (("L", 1), ("R", 0)):
                idx = [names.index(c) for c in REGIONS[lobe] if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
                if idx:
                    keys.append((lobe, side)); X.append(np.nanmean(A[idx][:, ok], axis=0))
        X = np.array(X)
        # deviation (decided before any outcome statistic was viewed; only exclusion counts were): windows in which every channel of
        # some cell was rejected are dropped listwise instead of dropping the whole recording
        fin = np.isfinite(X).all(axis=0)
        X = X[:, fin]
        if X.shape[1] < MIN_CLEAN:
            return {"file": Path(path).name, "excluded": f"clean_windows_after_cell_rejection<{MIN_CLEAN}:{X.shape[1]}"}
        ev = np.linalg.eigvalsh(np.cov(X))[::-1]
        obs = resid_group_r(X, keys)
        rng = np.random.default_rng(0)
        null = {g: [] for g in obs}
        n = X.shape[1]
        for _ in range(N_PERM):
            Xs = np.array([np.roll(r, int(rng.integers(SHIFT_MIN, max(SHIFT_MIN + 1, n - SHIFT_MIN)))) for r in X])
            rr = resid_group_r(Xs, keys)
            for g in null:
                null[g].append(rr[g])
        gmean = X.mean(axis=0, keepdims=True)
        top = keys[int(np.argmax((X - gmean).mean(axis=1)))]
        return {"file": Path(path).name, "n_clean": int(X.shape[1]), "pc1": float(ev[0] / ev.sum()), "obs": obs,
                "null": {g: float(np.mean(v)) for g, v in null.items()}, "top_g": f"{top[0]}_{top[1]}"}
    except Exception as exc:  # noqa: BLE001
        return {"file": Path(path).name, "excluded": "error:" + repr(exc)[:100]}


def boot(vals, n=2000, seed=0):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        files = sorted(glob.glob("data/openneuro/ds003775/*/ses-t1/eeg/*resteyesc*.edf"))
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(w) as ex, open(sys.argv[2], "w") as fh:
            for r in ex.map(one, files):
                fh.write(json.dumps(r) + "\n"); fh.flush()
    else:
        from neurolens.evaluation.prereg import clopper_pearson
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        ok = [r for r in rows if "excluded" not in r]
        pc1 = [r["pc1"] for r in ok]
        h2 = [r["obs"]["homologous"] - r["null"]["homologous"] for r in ok]
        h3 = [r["obs"]["near"] - r["obs"]["far"] for r in ok]
        k = sum(r["top_g"].split("_")[0] in ("occipital", "parietal") for r in ok)
        ci4 = [round(float(x), 3) for x in clopper_pearson(k, len(ok))]
        res = {"n_files": len(rows), "n_used": len(ok), "excluded": [r for r in rows if "excluded" in r],
               "H1": {"mean_pc1": round(float(np.mean(pc1)), 3), "ci95": boot(pc1)},
               "H2": {"mean_excess_r_homologous_over_null": round(float(np.mean(h2)), 3), "ci95": boot(h2),
                      "mean_obs_r": round(float(np.mean([r["obs"]["homologous"] for r in ok])), 3), "mean_null_r": round(float(np.mean([r["null"]["homologous"] for r in ok])), 3)},
               "H3": {"mean_near_minus_far": round(float(np.mean(h3)), 3), "ci95": boot(h3),
                      "mean_near": round(float(np.mean([r["obs"]["near"] for r in ok])), 3), "mean_far": round(float(np.mean([r["obs"]["far"] for r in ok])), 3)},
               "H4": {"k": k, "n": len(ok), "share": round(k / len(ok), 3), "ci95": ci4}}
        res["H1"]["confirmed"] = bool(res["H1"]["mean_pc1"] >= 0.50 and res["H1"]["ci95"][0] >= 0.45)
        res["H2"]["confirmed"] = bool(res["H2"]["mean_excess_r_homologous_over_null"] >= 0.10 and res["H2"]["ci95"][0] > 0.05)
        res["H3"]["confirmed"] = bool(res["H3"]["ci95"][1] <= 0.05)
        res["H4"]["confirmed"] = bool(res["H4"]["share"] >= 0.90 and ci4[0] >= 0.85)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
