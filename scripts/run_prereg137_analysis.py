"""Increment 137 (docs/preregistration_increment137.md): false-alarm sources of the real-time monitor and pre-specified post-filters.

    PYTHONPATH=src python scripts/run_prereg137_analysis.py [CACHE_DIR] [OUT.json]
"""
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurolens.evaluation.matching import Detection, score_record  # noqa: E402
from neurolens.evaluation.ml import featurize  # noqa: E402
from neurolens.evaluation.runner import ScoringRules  # noqa: E402
from neurolens.layer4_detect.ml_ictal import load_model, probability_runs  # noqa: E402

FOLDS = {"A": {"chb06", "PN03", "PN10"}, "B": {"PN01", "PN06", "PN14"}}
QUANTS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
RULES = ScoringRules()


def patient(file):
    return file.split("/")[0]


def load_records(cache):
    recs = []
    for p in sorted(Path(cache).glob("stream_*.pkl")):
        rec, _ = pickle.loads(p.read_bytes())
        recs.append(rec)
    return recs


def detections(rec, model, thr, min_ep):
    """Raw detections of point A with their pre-registered attributes CH1 and HF."""
    f = rec.features
    X = featurize(f, 1)
    t = np.asarray(f.epoch_times, float)
    p = model.predict_proba(X) if len(X) else np.zeros(0)
    rms = np.asarray(f.epoch_rms, float)
    gam = np.asarray(f.epoch_relpow["gamma"], float)
    out = []
    for a, b, pm in probability_runs(p, thr, min_ep):
        r = rms[a:b]
        ch1 = float(np.median(r.max(axis=1) / np.maximum(np.median(r, axis=1), 1e-9)))
        hf = float(np.median(gam[a:b].mean(axis=1)))
        d = Detection(float(t[a]), float(t[b - 1]), float(pm), t_known=float(t[min(b - 1, a + min_ep - 1)]))
        out.append((d, ch1, hf))
    return out


def is_true(d, rec):
    return any(d.t_end >= s.onset_s - RULES.pre_s and d.t_start <= s.offset_s + RULES.post_s for s in rec.annotation.seizures)


def score(recs, dets, keep):
    """Pooled score of the detections surviving ``keep(ch1, hf)``."""
    tp = fp = n = 0
    hours = 0.0
    for rec in recs:
        ds = [d for d, c, h in dets[rec.annotation.file] if keep(c, h)]
        s = score_record(rec.annotation.file, rec.annotation.seizures, ds, rec.duration_s, RULES.pre_s, RULES.post_s, RULES.merge_gap_s)
        tp, fp, n, hours = tp + s.tp, fp + s.fp, n + s.n_seizures, hours + rec.duration_s / 3600
    return {"tp": tp, "n": n, "fp": fp, "hours": hours, "sens": tp / n if n else float("nan"), "fa_h": fp / hours if hours else float("nan")}


def auc(neg, pos):
    """P(score of a false alarm > score of a true alarm) (Mann-Whitney)."""
    if not len(neg) or not len(pos):
        return float("nan")
    return float(np.mean([(x > y) + 0.5 * (x == y) for x in neg for y in pos]))


def choose(train, dets, stat_fn_names):
    """Threshold(s) minimising training false alarms with at most one training seizure lost (grid = quantiles of training detections)."""
    allc = np.array([c for r in train for _, c, _ in dets[r.annotation.file]])
    allh = np.array([h for r in train for _, _, h in dets[r.annotation.file]])
    base = score(train, dets, lambda c, h: True)
    qc = [float(np.quantile(allc, q)) for q in QUANTS] if len(allc) else []
    qh = [float(np.quantile(allh, q)) for q in QUANTS] if len(allh) else []
    cands = []
    if "F1" in stat_fn_names:
        cands += [((t1, None), lambda c, h, t1=t1: c < t1) for t1 in qc]
    if "F2" in stat_fn_names:
        cands += [((None, t2), lambda c, h, t2=t2: h < t2) for t2 in qh]
    if "F12" in stat_fn_names:
        cands += [((t1, t2), lambda c, h, t1=t1, t2=t2: c < t1 and h < t2) for t1, t2 in itertools.product(qc, qh)]
    best = None
    for par, fn in cands:
        s = score(train, dets, fn)
        if s["tp"] >= base["tp"] - 1 and (best is None or s["fp"] < best[2]["fp"]):
            best = (par, fn, s)
    return best, base


def main(cache, out):
    cfg = yaml.safe_load((ROOT / "configs/ml.yaml").read_text(encoding="utf-8"))["realtime"]
    model = load_model(ROOT / cfg["model"])
    recs = load_records(cache)
    res = {"n_records": len(recs), "model": cfg["model"], "threshold": cfg["threshold"], "min_epochs": cfg["min_epochs"]}
    dets = {r.annotation.file: detections(r, model, cfg["threshold"], cfg["min_epochs"]) for r in recs}
    base = score(recs, dets, lambda c, h: True)
    res["baseline"] = base
    # Part 1: descriptive
    tp_c, fa_c, tp_h, fa_h, per = [], [], [], [], {}
    for r in recs:
        for d, c, h in dets[r.annotation.file]:
            (tp_c if is_true(d, r) else fa_c).append(c)
            (tp_h if is_true(d, r) else fa_h).append(h)
            per.setdefault(patient(r.annotation.file), [0, 0])[0 if is_true(d, r) else 1] += 1

    def q(a):
        return [float(np.quantile(a, x)) for x in (0.25, 0.5, 0.75)] if len(a) else None
    res["part1"] = {"n_true": len(tp_c), "n_false": len(fa_c), "CH1_true_q": q(tp_c), "CH1_false_q": q(fa_c), "HF_true_q": q(tp_h), "HF_false_q": q(fa_h),
                    "AUC_CH1": auc(fa_c, tp_c), "AUC_HF": auc(fa_h, tp_h), "per_patient_true_false": per}
    # Part 2: 2-fold by patient
    pooled = {}
    for name in ("F1", "F2", "F12"):
        tot = {"tp": 0, "n": 0, "fp": 0, "hours": 0.0}
        folds = {}
        for k, pats in FOLDS.items():
            test = [r for r in recs if patient(r.annotation.file) in pats]
            train = [r for r in recs if patient(r.annotation.file) not in pats]
            best, _ = choose(train, dets, [name])
            if best is None:
                fn, par = (lambda c, h: True), None
            else:
                par, fn = best[0], best[1]
            s = score(test, dets, fn)
            folds[k] = {"params": par, **s}
            for key in tot:
                tot[key] += s[key]
        tot["sens"], tot["fa_h"] = tot["tp"] / tot["n"], tot["fp"] / tot["hours"]
        pooled[name] = {"pooled_test": tot, "folds": folds}
    res["part2"] = pooled
    b = base
    for name, v in pooled.items():
        t = v["pooled_test"]
        lost = b["tp"] - t["tp"]
        v["candidate"] = bool(t["fa_h"] <= 0.7 * b["fa_h"] and lost <= 2)
        v["target_le_1fa_sens_ge_0_6"] = bool(t["fa_h"] <= 1.0 and t["sens"] >= 0.6)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out_streams", sys.argv[2] if len(sys.argv) > 2 else ROOT / "docs/increment137_analysis.json")
