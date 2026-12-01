"""Increment 104, SECONDARY / EXPLORATORY (declared in the pre-registration; the EEG results by condition were already known from increment 103):
paired change of EEG measures vs paired change of per-trial PVT measures.   python scripts/explore_pvt_eeg_104.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

eeg = [json.loads(l) for l in open("docs/increment103_ds004902_ec.jsonl")]
pvt = [json.loads(l) for l in open("docs/increment104_pvt_trials.jsonl")]
E, V = {}, {}
for r in eeg:
    E.setdefault(r["sub"], {})[r["ses"]] = r
for r in pvt:
    V.setdefault(r["sub"], {})[r["ses"]] = r
subs = [s for s in E if s in V and all(k in E[s] and E[s][k]["eligible"] for k in (1, 2)) and all(k in V[s] for k in (1, 2))]
rng = np.random.default_rng(0)
out = {"n_pairs_EEG_and_PVT": len(subs)}
for ek in ("A_common", "A_common_res", "G_a", "pc1_share"):
    for pk in ("lapse_prop", "mean_recip", "median_rt"):
        x = np.array([E[s][2][ek] - E[s][1][ek] for s in subs]); y = np.array([V[s][2][pk] - V[s][1][pk] for s in subs])
        rho = float(spearmanr(x, y)[0])
        b = [float(spearmanr(x[i], y[i])[0]) for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
        out[f"rho_d{ek}_vs_d{pk}"] = {"rho": round(rho, 3), "ci95": [round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)]}
for ek in ("A_common", "A_common_res", "G_a", "pc1_share"):
    d = np.array([E[s][2][ek] - E[s][1][ek] for s in subs]); bm = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(2000)]
    out[f"mean_d{ek}"] = {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)]}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, v)
