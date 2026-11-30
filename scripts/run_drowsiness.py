"""Increment 92 (pre-registered: docs/preregistration_increment92.md): W vs N1 in the sleep-onset period.

    PYTHONPATH=src python scripts/run_drowsiness.py fit data/inc69 OUT_MODEL.json     # development only (BOAS + ds007181)
    PYTHONPATH=src python scripts/run_drowsiness.py test data/inc69 OUT_MODEL.json OUT_RESULT.json   # frozen model on HMC + EESM19
"""
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEATS = ["po_rel_alpha", "po_theta_alpha", "po_alpha_dom_frac", "fc_rel_theta"]


def load(root, centre):
    for f in sorted(glob.glob(f"{root}/{centre}_*.pkl")):
        d = pickle.load(open(f, "rb"))
        n = d["night"] if isinstance(d, dict) else d
        y = np.asarray(n.y)
        n2 = np.where(y == 2)[0]
        end = n2[0] if len(n2) else len(y)
        idx = np.array([i for i in range(end) if y[i] in (0, 1)], int)
        if idx.size == 0 or len(set(y[idx].tolist())) < 2:
            continue
        cols = [n.names.index(k) for k in FEATS]
        yield n.subject, np.asarray(n.F)[idx][:, cols], (y[idx] == 1).astype(int)


def gather(root, centres):
    S, X, Y, C = [], [], [], []
    for c in centres:
        for s, x, y in load(root, c):
            S += [str(s)] * len(y); X.append(x); Y.append(y); C += [c] * len(y)
    return np.array(S), np.vstack(X), np.concatenate(Y), np.array(C)


def boot_ci(S, y, p, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed); subs = np.unique(S); idx = {s: np.where(S == s)[0] for s in subs}; v = []
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
        try:
            v.append(fn(y[pick], p[pick]))
        except ValueError:
            pass
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


if __name__ == "__main__":
    mode, root = sys.argv[1], sys.argv[2]
    if mode == "fit":
        S, X, y, C = gather(root, ["boas", "ds7181"])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = LogisticRegression(C=1.0, max_iter=1000).fit((X - mu) / sd, y)
        p = m.decision_function((X - mu) / sd)
        w = np.sort(p[y == 0]); thr = float(np.quantile(w, 0.80))     # specificity 0.80 on development
        Path(sys.argv[3]).write_text(json.dumps({"features": FEATS, "mu": mu.tolist(), "sd": sd.tolist(), "coef": m.coef_[0].tolist(),
                                                 "intercept": float(m.intercept_[0]), "threshold": thr,
                                                 "dev": {"n_epochs": int(len(y)), "n_N1": int(y.sum()), "n_subjects": int(len(set(S))),
                                                         "auc": round(float(roc_auc_score(y, p)), 3)}}, indent=1))
        print("dev:", json.load(open(sys.argv[3]))["dev"], "thr", round(thr, 3))
    else:
        M = json.load(open(sys.argv[3]))
        S, X, y, C = gather(root, ["hmc", "eesm19"])
        fin = np.isfinite(X).all(1)      # deviation from the pre-registration (not foreseen): non-finite epochs are dropped and counted
        n_dropped = {c: int(((~fin) & (C == c)).sum()) for c in ("hmc", "eesm19")}
        S, X, y, C = S[fin], X[fin], y[fin], C[fin]
        p = ((X - np.array(M["mu"])) / np.array(M["sd"])) @ np.array(M["coef"]) + M["intercept"]
        pred = p >= M["threshold"]
        sens = lambda yy, pp: float(((pp >= M["threshold"]) & (yy == 1)).sum() / max(1, (yy == 1).sum()))
        spec = lambda yy, pp: float(((pp < M["threshold"]) & (yy == 0)).sum() / max(1, (yy == 0).sum()))
        res = {"non_finite_epochs_dropped": n_dropped, "n_epochs": int(len(y)), "n_N1": int(y.sum()), "n_subjects": int(len(set(S))),
               "auc_pooled": round(float(roc_auc_score(y, p)), 3), "auc_pooled_ci": boot_ci(S, y, p, roc_auc_score),
               "sens": round(sens(y, p), 3), "spec": round(spec(y, p), 3),
               "sens_ci": boot_ci(S, y, p, sens), "spec_ci": boot_ci(S, y, p, spec), "per_centre": {}}
        for c in ("hmc", "eesm19"):
            k = C == c
            res["per_centre"][c] = {"auc": round(float(roc_auc_score(y[k], p[k])), 3), "n_epochs": int(k.sum()), "n_subjects": int(len(set(S[k])))}
        h1 = res["auc_pooled"] >= 0.80 and res["auc_pooled_ci"][0] > 0.75 and all(v["auc"] >= 0.70 for v in res["per_centre"].values())
        h2 = res["sens"] >= 0.70 and res["spec"] >= 0.70
        res["B_H1"], res["B_H2"] = bool(h1), bool(h2)
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
