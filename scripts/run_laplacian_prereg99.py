"""Increment 99 (pre-registered: docs/preregistration_increment99.md): surface Laplacian vs CAR on ds003775.

    PYTHONPATH=src python scripts/run_laplacian_prereg99.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src python scripts/run_laplacian_prereg99.py assess OUT.jsonl OUT.json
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
MIN_CLEAN = 30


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


def cells_series(sig, spatial):
    from neurolens.layer3_features.regional import REGIONS, regional_series
    ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=4.0, spatial=spatial)
    names = ser["channels"]
    A = np.asarray(ser["log10_abs"]["alpha"], float).copy()
    for ch, bad in ser.get("bad_windows_by_channel", {}).items():
        if ch in names and bad:
            A[names.index(ch), list(bad)] = np.nan
    ok = np.array([not a for a in ser["artefact"]])
    keys, X = [], []
    for lobe in LOBES:
        for side, odd in (("L", 1), ("R", 0)):
            idx = [names.index(c) for c in REGIONS[lobe] if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if idx:
                keys.append((lobe, side)); X.append(np.nanmean(A[idx], axis=0))
    return keys, np.array(X), ok


def raw_group_r(X, keys):
    R = np.corrcoef(X)
    acc = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            g = group(keys[i], keys[j])
            if g:
                acc.setdefault(g, []).append(np.arctanh(np.clip(R[i, j], -0.999, 0.999)))
    return {g: float(np.tanh(np.mean(v))) for g, v in acc.items()}


def one(path):
    from neurolens.layer1_ingest.registry import ingest
    try:
        sig = ingest(path)
        kc, Xc, okc = cells_series(sig, "car")
        kl, Xl, okl = cells_series(sig, "laplacian")
        keep = okc & okl & np.isfinite(Xc).all(axis=0) & np.isfinite(Xl).all(axis=0)     # identical windows for both references
        if keep.sum() < MIN_CLEAN:
            return {"file": Path(path).name, "excluded": f"clean_windows<{MIN_CLEAN}:{int(keep.sum())}"}
        out = {"file": Path(path).name, "n_clean": int(keep.sum())}
        for tag, keys, X in (("car", kc, Xc), ("csd", kl, Xl)):
            Xk = X[:, keep]
            ev = np.linalg.eigvalsh(np.cov(Xk))[::-1]
            top = keys[int(np.argmax(Xk.mean(axis=1)))]
            out[tag] = {"pc1": float(ev[0] / ev.sum()), "top": f"{top[0]}_{top[1]}", "r": raw_group_r(Xk, keys)}
        return out
    except Exception as exc:  # noqa: BLE001
        return {"file": Path(path).name, "excluded": "error:" + repr(exc)[:100]}


def boot(vals, n=2000, seed=0):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        used98 = {json.loads(l)["file"] for l in open("docs/increment98_ds003775.jsonl") if "excluded" not in json.loads(l)}
        files = [f for f in sorted(glob.glob("data/openneuro/ds003775/*/ses-t1/eeg/*resteyesc*.edf")) if Path(f).name in used98]
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(w) as ex, open(sys.argv[2], "w") as fh:
            for r in ex.map(one, files):
                fh.write(json.dumps(r) + "\n"); fh.flush()
    else:
        from neurolens.evaluation.prereg import clopper_pearson
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        ok = [r for r in rows if "excluded" not in r]
        d_pc1 = [r["csd"]["pc1"] - r["car"]["pc1"] for r in ok]
        post = lambda t: sum(r[t]["top"].split("_")[0] in ("occipital", "parietal") for r in ok)  # noqa: E731
        k = post("csd"); kc = post("car")
        ci2 = [round(float(x), 3) for x in clopper_pearson(k, len(ok))]
        h3 = [r["csd"]["r"]["near"] - r["csd"]["r"]["far"] for r in ok]
        h3c = [r["car"]["r"]["near"] - r["car"]["r"]["far"] for r in ok]
        res = {"n_files": len(rows), "n_used": len(ok), "excluded": [r for r in rows if "excluded" in r],
               "H1": {"mean_pc1_car": round(float(np.mean([r["car"]["pc1"] for r in ok])), 3), "mean_pc1_csd": round(float(np.mean([r["csd"]["pc1"] for r in ok])), 3),
                      "mean_diff_csd_minus_car": round(float(np.mean(d_pc1)), 3), "ci95": boot(d_pc1)},
               "H2": {"k": k, "n": len(ok), "share": round(k / len(ok), 3), "ci95": ci2, "car_share_descriptive": round(kc / len(ok), 3)},
               "H3": {"mean_near_minus_far_csd": round(float(np.mean(h3)), 3), "ci95": boot(h3), "car_descriptive": round(float(np.mean(h3c)), 3),
                      "mean_near_csd": round(float(np.mean([r["csd"]["r"]["near"] for r in ok])), 3), "mean_far_csd": round(float(np.mean([r["csd"]["r"]["far"] for r in ok])), 3)}}
        from collections import Counter
        res["H2"]["top_cells_csd"] = dict(Counter(r["csd"]["top"] for r in ok))
        res["H1"]["confirmed"] = bool(res["H1"]["mean_diff_csd_minus_car"] <= -0.20 and res["H1"]["ci95"][1] <= -0.15)
        res["H2"]["confirmed"] = bool(res["H2"]["share"] >= 0.90 and ci2[0] >= 0.85)
        res["H3"]["confirmed"] = bool(res["H3"]["mean_near_minus_far_csd"] >= 0.10 and res["H3"]["ci95"][0] > 0.05)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
