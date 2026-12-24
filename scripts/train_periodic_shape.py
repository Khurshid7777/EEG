"""Increment 156: training of configs/models/periodic_shape_gbm_v2.json (docs/preregistration_increment156.md, amendment 1).

    PYTHONPATH=src:scripts python scripts/train_periodic_shape.py chains DIR LIB.npz      # resumable; DIR/normals.jsonl, DIR/trains.jsonl
    PYTHONPATH=src:scripts python scripts/train_periodic_shape.py fit DIR [MODEL.json]    # cross-validation, then the model

Recordings: the normal ones of increment 20 without the 40 that serve as the background of the test imitations.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

KINDS, SEED = ("real", "real", "synth", "synth", "ctrl"), 21
REVIEW, CRITICAL = 3.2, 4.2                     # about 5% and 1% of the normal recordings in cross-validation


def backgrounds():
    from assess_periodic import items, labels, rows20

    lab, kept = labels(), {k[1][0] for k in items("imitation")}
    ids = sorted({int(r["record_id"]) for r in rows20() if not r["abnormal"]} - kept)
    return [(i, lab[i].age_years) for i in ids]


def signal(i, age):
    """As in the pipeline: filters, average reference, 19 channels at 128 Hz (kept as int16 x 0.1 uV during the development)."""
    from assess_periodic import NMT
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer4_detect import periodic_discharges as shapes
    from neurolens.pipeline.config_loader import load_configs
    from neurolens.pipeline.pipeline import rereference

    s = ingest(NMT / "normal" / f"{i:07d}.edf")
    x = shapes.prepare(rereference(apply_filters(s.with_signal((s.signal * 100).astype(np.float32)), load_configs().filters), scheme="average"))
    return None if x is None else (np.round(x * 10).clip(-32767, 32767).astype(np.int16).astype(np.float32) / 10).astype(float)


def one(a):
    from neurolens.layer4_detect import periodic_discharges as shapes
    from periodic_imitations import insert

    (i, age), lib = a
    x = signal(i, age)
    if x is None:
        return [], []
    band, slim = shapes.heart_band(age), lambda c: {"t0": c["t0"], "t1": c["t1"], "hz": c["hz"], "x": c["x"]}  # noqa: E731
    normal = [{"id": i, "chains": [slim(c) for c in shapes.find_chains(x, band)]}]
    if x.shape[1] < 128 * 60 * len(KINDS):
        return normal, []
    with np.load(lib) as z:
        y, trains, _ = insert(x, np.random.default_rng([SEED, i]), {k: z[k] for k in z.files}, KINDS)
    found = shapes.find_chains(y, band)
    return normal, [{"id": i, **t, "chains": [slim(c) for c in found if c["t0"] < t["t1"] and c["t1"] > t["t0"]]} for t in trains]


def chains(folder, lib):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n, p = folder / "normals.jsonl", folder / "trains.jsonl"
    done = {json.loads(x)["id"] for x in n.read_text().splitlines()} if n.exists() else set()
    todo = [b for b in backgrounds() if b[0] not in done]
    with ProcessPoolExecutor(4) as ex, n.open("a") as fn, p.open("a") as fp:
        for a, b in ex.map(one, [(t, lib) for t in todo]):
            fp.writelines(json.dumps(r) + "\n" for r in b)
            fn.writelines(json.dumps(r) + "\n" for r in a)
            fp.flush(), fn.flush()


def matrix(rows):
    """Full precision, exactly as in the program. In v1 the normal recordings were stored with 5 digits and the imitations with all
    of them: the trees knew the source of a chain by its last digits, and cross-validation showed 1% of marks instead of 9%."""
    from neurolens.layer4_detect.periodic_discharges import FEATURES

    return np.array([c["x"] for r in rows for c in r["chains"]]).reshape(-1, len(FEATURES))


def last_digits(rows):
    """Share of the values that five digits describe exactly: must be about the same (zero) for every source."""
    x = matrix(rows)
    x = x[:, [0, 13, 14, 15]]                                           # logarithms: never round by nature
    return float(np.mean(np.abs(x - np.round(x, 5)) < 1e-12))


def fit_model(normals, trains):
    from periodic_imitations import overlaps
    from sklearn.ensemble import HistGradientBoostingClassifier

    neg, pos, w = matrix(normals + [t for t in trains if t["kind"] == "ctrl"]), [], []
    for t in trains:
        good = [c for c in t["chains"] if overlaps(c["t0"], c["t1"], t) and abs(c["hz"] / t["hz"] - 1) < .2]
        if t["kind"] != "ctrl" and t["dur"] >= 10 and good:
            pos.append(matrix([{"chains": good}]))
            w.append(np.full(len(good), 1 / len(good)))
    pos, w = np.vstack(pos), np.concatenate(w)
    m = HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=.1, l2_regularization=5, min_samples_leaf=60)
    return m.fit(np.vstack([pos, neg]), np.r_[np.ones(len(pos)), np.zeros(len(neg))], sample_weight=np.r_[w / w.sum() * len(neg), np.ones(len(neg))])


def fit(folder, dst=None):
    from neurolens.layer4_detect.ml_ictal import export_hist_gbm
    from neurolens.layer4_detect.periodic_discharges import FEATURES

    normals, trains = ([json.loads(x) for x in (Path(folder) / f"{k}.jsonl").read_text().splitlines()] for k in ("normals", "trains"))
    ids = np.array(sorted({r["id"] for r in normals}))
    digits = [last_digits(normals), last_digits(trains)]
    assert max(digits) < .01, f"the features of one source are rounded: {digits}"
    for seed in range(4):
        fold, top = dict(zip(np.random.default_rng(seed).permutation(ids).tolist(), np.arange(ids.size) % 5)), []
        for k in range(5):
            m = fit_model([r for r in normals if fold[r["id"]] != k], [t for t in trains if fold[t["id"]] != k])
            top += [m.decision_function(matrix([r])).max() if r["chains"] else -99 for r in normals if fold[r["id"]] == k]
        print("cross-validation", seed, "normal recordings with a mark: review", round(np.mean(np.array(top) >= REVIEW), 4), "critical", round(np.mean(np.array(top) >= CRITICAL), 4), flush=True)
    if dst:
        n = {k: sum(t["kind"] == k for t in trains) for k in ("real", "synth", "ctrl")}
        export_hist_gbm(fit_model(normals, trains), list(FEATURES), {
            "name": "periodic_shape_gbm_v2", "increment": 156, "review_threshold": REVIEW, "critical_threshold": CRITICAL,
            "trained_on": f"{len(normals)} normal NMT recordings; {n['real']} trains of real interictal discharges of "
                          f"{len({t['patient'] for t in trains if 'patient' in t})} vepiset patients, {n['synth']} trains of drawn shapes and {n['ctrl']} control "
                          "trains, put into the same recordings",
            "thresholds_from": "cross-validation by recording: about 5% and 1% of the normal training recordings get a mark"}).save(dst)


if __name__ == "__main__":
    {"chains": chains, "fit": fit}[sys.argv[1]](*sys.argv[2:])
