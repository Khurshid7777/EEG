"""Increment 93 (pre-registered: docs/preregistration_increment93.md): W vs N1, features normalised on the record's own first 5 min.

    PYTHONPATH=src python scripts/run_drowsiness2.py fit data/inc69 OUT_MODEL.json
    PYTHONPATH=src python scripts/run_drowsiness2.py test data/inc69 OUT_MODEL.json OUT_RESULT.json
"""
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_drowsiness import boot_ci  # noqa: E402

DELTA = ["po_rel_alpha", "po_theta_alpha", "po_alpha_dom_frac", "fc_rel_theta"]
RAW = ["po_alpha_fluct"]
BASE_N = 10


def load(root, centre):
    for f in sorted(glob.glob(f"{root}/{centre}_*.pkl")):
        d = pickle.load(open(f, "rb"))
        n = d["night"] if isinstance(d, dict) else d
        y, F = np.asarray(n.y), np.asarray(n.F)
        if len(y) <= BASE_N:
            continue
        base = np.nanmedian(F[:BASE_N], axis=0)
        n2 = np.where(y == 2)[0]
        end = n2[0] if len(n2) else len(y)
        idx = np.array([i for i in range(BASE_N, end) if y[i] in (0, 1)], int)
        if idx.size == 0 or len(set(y[idx].tolist())) < 2:
            continue
        cols_d = [n.names.index(k) for k in DELTA]
        cols_r = [n.names.index(k) for k in RAW]
        X = np.column_stack([F[idx][:, cols_d] - base[cols_d], F[idx][:, cols_r]])
        yield n.subject, X, (y[idx] == 1).astype(int)


def gather(root, centres):
    S, X, Y, C = [], [], [], []
    for c in centres:
        for s, x, y in load(root, c):
            S += [str(s)] * len(y); X.append(x); Y.append(y); C += [c] * len(y)
    S, X, Y, C = np.array(S), np.vstack(X), np.concatenate(Y), np.array(C)
    fin = np.isfinite(X).all(1)
    return S[fin], X[fin], Y[fin], C[fin], int((~fin).sum())


if __name__ == "__main__":
    mode, root = sys.argv[1], sys.argv[2]
    if mode == "fit":
        S, X, y, C, nd = gather(root, ["boas", "ds7181"])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = LogisticRegression(C=1.0, max_iter=1000).fit((X - mu) / sd, y)
        p = m.decision_function((X - mu) / sd)
        thr = float(np.quantile(p[y == 0], 0.80))
        out = {"features": DELTA + RAW, "mu": mu.tolist(), "sd": sd.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
               "threshold": thr, "dev": {"n_epochs": int(len(y)), "n_N1": int(y.sum()), "n_subjects": int(len(set(S))),
                                         "auc": round(float(roc_auc_score(y, p)), 3), "dropped": nd}}
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
        print("dev:", out["dev"], "thr", round(thr, 3))
    else:
        M = json.load(open(sys.argv[3]))
        S, X, y, C, nd = gather(root, ["hmc", "eesm19"])
        p = ((X - np.array(M["mu"])) / np.array(M["sd"])) @ np.array(M["coef"]) + M["intercept"]
        sens = lambda yy, pp: float(((pp >= M["threshold"]) & (yy == 1)).sum() / max(1, (yy == 1).sum()))
        spec = lambda yy, pp: float(((pp < M["threshold"]) & (yy == 0)).sum() / max(1, (yy == 0).sum()))
        res = {"non_finite_dropped": nd, "n_epochs": int(len(y)), "n_N1": int(y.sum()), "n_subjects": int(len(set(S))),
               "auc_pooled": round(float(roc_auc_score(y, p)), 3), "auc_pooled_ci": boot_ci(S, y, p, roc_auc_score),
               "sens": round(sens(y, p), 3), "spec": round(spec(y, p), 3), "sens_ci": boot_ci(S, y, p, sens), "spec_ci": boot_ci(S, y, p, spec), "per_centre": {}}
        for c in ("hmc", "eesm19"):
            k = C == c
            res["per_centre"][c] = {"auc": round(float(roc_auc_score(y[k], p[k])), 3), "n_epochs": int(k.sum()), "n_subjects": int(len(set(S[k])))}
        res["B1_H1"] = bool(res["auc_pooled"] >= 0.80 and res["auc_pooled_ci"][0] > 0.75 and all(v["auc"] >= 0.70 for v in res["per_centre"].values()))
        res["B1_H2"] = bool(res["sens"] >= 0.70 and res["spec"] >= 0.70)
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False))
