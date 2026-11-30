"""Increment 97, EXPLORATORY (not pre-registered; descriptive): inter-regional coupling of alpha and theta power over time.

For each recording: log10 absolute band power per 4-s window in 10 cells (lobe x hemisphere, midline excluded), Pearson r
between cells over windows, Fisher z, mean over subjects. Groups: homologous L-R (same lobe), same-hemisphere neighbours,
same-hemisphere far (frontal-occipital), cross-hemisphere non-homologous. eegmat: rest (_1) and counting (_2).

    PYTHONPATH=src python scripts/run_interregional.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from neurolens.layer1_ingest.registry import ingest
from neurolens.layer3_features.regional import REGIONS, regional_series

ORDER = ["frontal", "central", "parietal", "occipital"]     # anterior -> posterior chain; temporal handled separately
LOBES = ["frontal", "central", "temporal", "parietal", "occipital"]
NEAR = {("frontal", "central"), ("central", "parietal"), ("parietal", "occipital"), ("temporal", "parietal"), ("temporal", "central"), ("temporal", "occipital")}


def cells(names):
    out = {}
    for lobe in LOBES:
        for side, odd in (("L", 1), ("R", 0)):
            idx = [names.index(c) for c in REGIONS[lobe] if c in names and not c.endswith("z") and (int(c[-1]) % 2 == odd)]
            if idx:
                out[(lobe, side)] = idx
    return out


pc1 = []


def one(path, band):
    s = ingest(path)
    ser = regional_series(s.signal, list(s.channel_names), s.sampling_rate_hz, win_s=4.0)
    A = np.asarray(ser["log10_abs"][band], float)                      # ch x win
    ok = [i for i, a in enumerate(ser["artefact"]) if not a]
    C = cells(ser["channels"])
    keys = list(C)
    X = np.array([np.nanmean(A[C[k]][:, ok], axis=0) for k in keys])   # cell x window
    R = np.corrcoef(X)
    ev = np.linalg.eigvalsh(np.cov(X))[::-1]
    pc1.append(float(ev[0] / ev.sum()))
    Xr = X - X.mean(axis=0, keepdims=True)           # remove the global (all-cell mean) fluctuation per window
    return keys, R, len(ok), np.corrcoef(Xr)


def group(k1, k2):
    (l1, s1), (l2, s2) = k1, k2
    if l1 == l2 and s1 != s2:
        return "homologous_LR"
    if s1 == s2:
        pair = {l1, l2}
        if pair == {"frontal", "occipital"}:
            return "same_hemi_far_frontal_occipital"
        return "same_hemi_neighbours" if tuple(sorted((l1, l2))) in {tuple(sorted(p)) for p in NEAR} else "same_hemi_other"
    return "cross_hemi_nonhomologous"


res = {}
for cond, suffix in (("rest", "_1"), ("counting", "_2")):
    for band in ("alpha", "theta"):
        acc, accr = {}, {}
        pc1.clear()
        for f in sorted(Path("data/eegmat").glob(f"Subject*{suffix}.edf")):
            keys, R, n, Rr = one(str(f), band)
            per, perr = {}, {}
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    g = group(keys[i], keys[j])
                    per.setdefault(g, []).append(np.arctanh(np.clip(R[i, j], -0.999, 0.999)))
                    perr.setdefault(g, []).append(np.arctanh(np.clip(Rr[i, j], -0.999, 0.999)))
            for g, v in per.items():
                acc.setdefault(g, []).append(float(np.nanmean(v)))
                accr.setdefault(g, []).append(float(np.nanmean(perr[g])))
        res[f"{cond}_{band}"] = {g: {"mean_r": round(float(np.tanh(np.mean(v))), 3), "n_subjects": len(v),
                                     "ci95_r": [round(float(np.tanh(np.mean(v) - 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))), 3),
                                                round(float(np.tanh(np.mean(v) + 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))), 3)]} for g, v in acc.items()}
        res[f"{cond}_{band}"]["_pc1_variance_share_mean"] = round(float(np.mean(pc1)), 3)
        res[f"{cond}_{band}"]["_after_global_removed_mean_r"] = {g: round(float(np.tanh(np.mean(v))), 3) for g, v in accr.items()}
        print(cond, band, "PC1", res[f"{cond}_{band}"]["_pc1_variance_share_mean"], "resid", res[f"{cond}_{band}"]["_after_global_removed_mean_r"], "raw", {g: v["mean_r"] for g, v in res[f"{cond}_{band}"].items() if isinstance(v, dict) and "mean_r" in v})
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
