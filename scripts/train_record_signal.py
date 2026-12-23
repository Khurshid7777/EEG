"""Train the record score that also reads the signal (increment 153; NMT, development records only).

    PYTHONPATH=src python scripts/train_record_signal.py features OUT_DIR             # features of whole records and of halves (needs data/nmt)
    PYTHONPATH=src python scripts/train_record_signal.py cv OUT_DIR docs/increment153_cv.json
    PYTHONPATH=src python scripts/train_record_signal.py fit OUT_DIR docs/increment153_cv.json configs/models/record_signal_v1.npz

Records: the 1,045 development records of record_gbm_v2 and the 850 normal records of increment 56 that are not in the
pilot rehearsal (docs/increment152_ids.json), which stays untouched for the test. Neighbouring numbers with the same age
and sex may be parts of one recording and stay in one fold.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

from neurolens.datasets.nmt import AMPLITUDE_SCALE, NMTClient  # noqa: E402
from neurolens.layer5_reasoning import record_signal as rs  # noqa: E402
from neurolens.layer5_reasoning.record_model import FEATURE_NAMES, record_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV_ROWS = ("docs/increment20_dev.json", "docs/increment20_metrics_new.json")
TARGET_SPECIFICITY = 0.83
BANDS_BELOW = (6.0, 12.0, 18.0, 60.0, 200.0)
GBM = dict(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=0)      # as record_gbm_v2


def records():
    recs = {r.record_id: r for r in NMTClient(ROOT / "data/nmt").labels()}
    rows = {int(r["record_id"]): r for f in DEV_ROWS for r in json.loads((ROOT / f).read_text())["records"]}
    held = set(json.loads((ROOT / "docs/increment152_ids.json").read_text())["record_ids"])
    extra = [i for i in json.loads((ROOT / "docs/increment56_nmt_fresh_ids.json").read_text())["record_ids"] if i not in held]
    assert not held & set(rows) and all(recs[i].loc == "train" for i in extra)
    return recs, rows, list(rows), extra


def groups(ids, recs) -> dict[int, int]:
    out, g, prev = {}, 0, None
    for i in sorted(ids):
        a, b = recs.get(prev), recs[i]
        g += not (a and i - prev <= 2 and (a.age_years, a.gender) == (b.age_years, b.gender))
        out[i], prev = g, i
    return out


def _features(item):
    rid, out = item
    path = Path(out) / f"{rid}.npz"
    if path.exists():
        return None
    from neurolens.pipeline.config_loader import load_configs
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters

    c = NMTClient(ROOT / "data/nmt")
    rec = next(r for r in c.labels() if r.record_id == rid)
    s = ingest(c.fetch(c.member_of(rec)))
    keep, n = {}, s.n_samples // 2
    for name, sl in (("all", slice(None)), ("first", slice(0, n)), ("second", slice(n, 2 * n))):
        try:
            f = rs.signal_features(apply_filters(s.with_signal(s.signal[:, sl] * AMPLITUDE_SCALE), load_configs().filters).signal, s.sampling_rate_hz, s.channel_names)
        except ValueError:                      # shorter than the filter
            f = None
        keep.update({f"{name}_{k}": v for k, v in (f or {}).items()})
    np.savez(path, **keep)
    return rid if "all_links" not in keep else None


def features(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _, _, dev, extra = records()
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        none = [r for r in ex.map(_features, [(i, str(out)) for i in dev + extra], chunksize=8) if r]
    print(len(dev), len(extra), "without features:", none, round(time.time() - t), "s")


def load(out: Path, ids, part="all"):
    got = {}
    for i in ids:
        with np.load(out / f"{i}.npz") as z:
            if f"{part}_links" in z.files:
                got[i] = {k: z[f"{part}_{k}"] for k in ("spectrum", "links")}
    return got


def fit_views(S, L, y):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.svm import SVC

    et = ExtraTreesClassifier(300, min_samples_leaf=3, max_features=0.2, class_weight="balanced", random_state=0).fit(S, y)
    mu, sd = L.mean(0), L.std(0) + 1e-9
    return et, (SVC(C=1.0, gamma="scale", class_weight="balanced").fit((L - mu) / sd, y), mu, sd)


def view_scores(m, S, L):
    et, (svm, mu, sd) = m
    return np.stack([rs.logit(et.predict_proba(S)[:, 1]), svm.decision_function((L - mu) / sd)], 1)


def matrix(feats, ids, ages):
    return [np.array([rs.with_age(feats[i][k], ages[i]) for i in ids]) for k in ("spectrum", "links")]


def prepare(out: Path):
    recs, rows, dev, extra = records()
    f = load(out, dev + extra)
    ages = {i: recs[i].age_years for i in f if recs[i].age_years is not None}
    dev, extra = [i for i in dev if i in ages], [i for i in extra if i in ages]
    return recs, rows, dev, extra, f, ages, groups(dev + extra, recs)


def _fold(item):
    out, k, seed = item
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold

    recs, rows, dev, extra, f, ages, g = prepare(out)
    keep = [n for n, c in enumerate(FEATURE_NAMES) if c != "robust_amplitude_uv"]
    y, gd = np.array([int(recs[i].abnormal) for i in dev]), np.array([g[i] for i in dev])
    tr, te = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, gd))[k]
    X = np.array([record_features(rows[i]) for i in dev], float)[:, keep]
    gbm = HistGradientBoostingClassifier(**GBM).fit(X[tr], y[tr])
    train = [dev[i] for i in tr] + [i for i in extra if g[i] not in set(gd[te])]
    m = fit_views(*matrix(f, train, ages), np.array([int(recs[i].abnormal) for i in train]))
    test = [dev[i] for i in te]
    res = {"whole": dict(zip(test, np.column_stack([rs.logit(gbm.predict_proba(X[te])[:, 1]), view_scores(m, *matrix(f, test, ages))]).tolist()))}
    halves = {r["record_id"]: r for r in json.loads((ROOT / "docs/increment26_halves_dev.json").read_text())["records"]}
    for part in ("first", "second"):
        fh = load(out, test, part)
        ok = [i for i in test if i in fh and "summary" in halves[i][part]]
        Xh = np.array([record_features(halves[i][part]["summary"] | {"age_years": ages[i]}) for i in ok], float)[:, keep]
        res[part] = dict(zip(ok, np.column_stack([rs.logit(gbm.predict_proba(Xh)[:, 1]), view_scores(m, *matrix(fh, ok, ages))]).tolist()))
    return res


def oof(out: Path, seed=0):
    parts: dict = {"whole": {}, "first": {}, "second": {}}
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(_fold, [(out, k, seed) for k in range(5)]):
            for p in parts:
                parts[p].update(r[p])
    return parts


def bands(p, y, age, target=TARGET_SPECIFICITY):
    out, lo = [], 0.0
    for hi in BANDS_BELOW:
        m = (age >= lo) & (age < hi) & (y == 0)
        out.append([hi, float(np.quantile(p[m] if m.sum() >= 30 else p[y == 0], target))])
        lo = hi
    return out


def by_age(age, table):
    return np.array([next(t for hi, t in table if a < hi) for a in age])


def cv(out: Path, dst: Path) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    recs, _, dev, extra, _, ages, g = prepare(out)
    parts = oof(out)
    ids = sorted(parts["whole"])
    Z, y, age = np.array([parts["whole"][i] for i in ids]), np.array([int(recs[i].abnormal) for i in ids]), np.array([ages[i] for i in ids])
    center, spread = Z.mean(0), Z.std(0)
    mix = lambda q: ((np.asarray(q) - center) / spread).mean(1)  # noqa: E731
    s = mix(Z)
    cal = LogisticRegression(C=1e6).fit(s[:, None], y)
    p, old = cal.predict_proba(s[:, None])[:, 1], Z[:, 0]
    table = [[hi, round(t, 4)] for hi, t in bands(p, y, age)]
    # honest estimate: thresholds from the other folds of records
    fold, hit = np.array([g[i] % 5 for i in ids]), {"new": np.zeros(len(ids), bool), "old": np.zeros(len(ids), bool)}
    for k in range(5):
        for name, v in (("new", p), ("old", old)):
            m = fold == k
            hit[name][m] = v[m] >= by_age(age[m], bands(v[~m], y[~m], age[~m]))
    rng, m6, d = np.random.default_rng(153), age >= 6, []
    for _ in range(1000):
        b = np.concatenate([rng.choice(np.flatnonzero(m6 & (y == c)), int((m6 & (y == c)).sum())) for c in (0, 1)])
        d.append(roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], old[b]))
    at = lambda v, q: float((v[m6 & (y == 1)] >= np.quantile(v[m6 & (y == 0)], q)).mean())  # noqa: E731
    both = [i for i in ids if i in parts["first"] and i in parts["second"]]
    thr = rs.logit(by_age(np.array([ages[i] for i in both]), table))
    h = [rs.logit(cal.predict_proba(mix([parts[k][i] for i in both])[:, None])[:, 1]) - thr for k in ("first", "second")]
    zone = next(w for w in np.arange(0, 3, 0.05) if (((h[0] > 0) != (h[1] > 0)) & (np.abs(h[0]) >= w)).sum() <= 0.10 * max(1, (np.abs(h[0]) >= w).sum()))
    lp = np.abs(rs.logit(p) - rs.logit(by_age(age, table)))
    res = {"n_normal": int((y == 0).sum()), "n_abnormal": int(y.sum()), "n_extra_normal": len(extra),
           "auc": {"new": roc_auc_score(y, p), "old": roc_auc_score(y, old), "new_6plus": roc_auc_score(y[m6], p[m6]), "old_6plus": roc_auc_score(y[m6], old[m6]),
                   "gain_6plus_ci95": np.quantile(d, [.025, .975]).tolist()},
           "sensitivity_6plus_at_specificity": {str(q): {"new": at(p, q), "old": at(old, q)} for q in (.75, .8, .83, .85, .9)},
           "thresholds_from_other_folds": {k: {"specificity": float(1 - v[m6 & (y == 0)].mean()), "sensitivity": float(v[m6 & (y == 1)].mean())} for k, v in hit.items()},
           "by_age": {str(hi): {"n": [int(((y == c) & (age < hi) & (age >= lo)).sum()) for c in (0, 1)], "specificity": float(1 - hit["new"][(y == 0) & (age < hi) & (age >= lo)].mean()),
                                "sensitivity": float(hit["new"][(y == 1) & (age < hi) & (age >= lo)].mean())} for lo, hi in zip((0, *BANDS_BELOW[:-1]), BANDS_BELOW)},
           "target_specificity": TARGET_SPECIFICITY, "threshold": float(np.quantile(p[y == 0], TARGET_SPECIFICITY)), "threshold_by_age": table,
           "borderline_logit": round(float(zone), 2), "borderline_share": float((lp < zone).mean()), "halves_flip": float(((h[0] > 0) != (h[1] > 0)).mean()),
           "center": center.tolist(), "spread": spread.tolist(), "final": [float(cal.coef_[0, 0]), float(cal.intercept_[0])]}
    dst.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def fit(out: Path, cv_f: Path, dst: Path) -> None:
    recs, _, dev, extra, f, ages, _ = prepare(out)
    ids, r = dev + extra, json.loads(cv_f.read_text())
    S, L = matrix(f, ids, ages)
    m = fit_views(S, L, np.array([int(recs[i].abnormal) for i in ids]))
    et, (svm, mu, sd) = m
    col: dict = {k: [] for k in ("feature", "threshold", "left", "right", "value")}
    root, at = [], 0
    for e in et.estimators_:
        t = e.tree_
        leaf = t.children_left < 0
        root.append(at)
        v = t.value[:, 0, :]
        for k, x in (("feature", np.where(leaf, 0, t.feature)), ("threshold", t.threshold), ("left", np.where(leaf, -1, t.children_left + at)),
                     ("right", np.where(leaf, -1, t.children_right + at)), ("value", v[:, 1] / v.sum(1))):
            col[k].append(x)
        at += t.node_count
    kinds = {"feature": np.int16, "threshold": np.float64, "left": np.int32, "right": np.int32, "value": np.float32}
    meta = {"name": "record_signal_v1", "task": "routine EEG normal vs abnormal (NMT, neurologist labels)", "n": len(ids), "increment": 153}
    np.savez_compressed(dst, **{k: np.concatenate(v).astype(kinds[k]) for k, v in col.items()}, root=np.array(root, np.int32),
                        support=svm.support_vectors_.astype(np.float32), dual=svm.dual_coef_[0], intercept=svm.intercept_[0], gamma=svm._gamma, mean=mu, scale=sd,
                        center=r["center"], spread=r["spread"], final=r["final"], meta=json.dumps(meta))
    model, want = rs.RecordSignalModel.load(dst), view_scores(m, S[:40], L[:40])
    got = np.array([model.scores(0.5, f[i], ages[i])[1:] for i in ids[:40]])
    assert np.allclose(got, want, atol=1e-3), np.abs(got - want).max()
    print(dst, round(dst.stat().st_size / 1e6, 1), "MB,", len(ids), "records")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"features": features, "cv": cv, "fit": fit}[cmd](*map(Path, a))
