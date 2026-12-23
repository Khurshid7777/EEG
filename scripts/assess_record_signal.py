"""Test of the signal score (docs/preregistration_increment153.md), one run.

    PYTHONPATH=src python scripts/assess_record_signal.py fetch
    PYTHONPATH=src python scripts/assess_record_signal.py external OUT.jsonl
    PYTHONPATH=src python scripts/assess_record_signal.py assess REHEARSAL_DIR OUT.jsonl docs/increment153_assess.json
"""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL, CV = ROOT / "configs/models/record_signal_v1.npz", ROOT / "docs/increment153_cv.json"


def scores(band_passed, summary, age):
    from neurolens.layer5_reasoning.record_model import RecordModel
    from neurolens.layer5_reasoning.record_signal import RecordSignalModel, signal_features
    from neurolens.pipeline.config_loader import load_configs

    icfg, cv = load_configs().impression, json.loads(CV.read_text())
    old = RecordModel.load(ROOT / icfg.record_model).probability({**summary, "age_years": age})
    f = signal_features(band_passed.signal, band_passed.sampling_rate_hz, band_passed.channel_names)
    new = RecordSignalModel.load(MODEL).probability(old, f, age) if f else None
    t_new = next((t for hi, t in cv["threshold_by_age"] if age < hi), cv["threshold"])
    t_old = icfg.threshold_for(age)
    return {"old": old, "new": new, "old_abnormal": old >= t_old, "new_abnormal": (new >= t_new) if f else old >= t_old}


def clients():
    from neurolens.datasets.ds004504 import Ds003775Client, Ds004504Client

    return {"ds003775": Ds003775Client(), "ds004504": Ds004504Client()}


def _external(item):
    name, rec = item
    from neurolens.contracts.signal import PatientInfo
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.pipeline import Pipeline

    base = {"set": name, "subject": rec.subject, "group": rec.group, "age": rec.age_years}
    try:
        s = ingest(clients()[name].fetch(rec), patient=PatientInfo(age_years=rec.age_years))
        p = Pipeline(provider_pref="template", run_ica=False)
        return {**base, **scores(apply_filters(s, p.cfg.filters), p.analyze_signal(s).result_json["record_summary"], rec.age_years)}
    except Exception as exc:  # noqa: BLE001 - listed in the report
        return {**base, "error": repr(exc)}


def _rehearsal(item):
    pid, path, age, truth, work = item
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.config_loader import load_configs

    d = json.loads((Path(work) / "results" / pid / "result.json").read_text())
    r = scores(apply_filters(ingest(path), load_configs().filters), d["record_summary"], age)
    assert abs(r["old"] - d["record_score"]["probability"]) < 6e-4 and r["old_abnormal"] == (d["record_score"].get("model_abnormal", d["record_score"]["abnormal"])), pid
    kept = d["record_score"].get("kept_rule_findings")
    return {"id": pid, "age": age, "doctor": truth, **r, **({"old_abnormal": True, "new_abnormal": True} if kept else {})}


def rate(k, n):
    from scipy.stats import beta

    return [k / n, float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0, n]


def assess(reh: Path, ext: Path, dst: Path) -> None:
    from sklearn.metrics import roc_auc_score

    ids = {r["file"]: r["id"] for r in csv.DictReader(open(reh / "work/id_map.csv"))}
    ages = {r["file"]: float(r["age_years"]) for r in csv.DictReader(open(reh / "in/ages.csv"))}
    todo = [(ids[r["file"]], str(reh / "in" / r["file"]), ages[r["file"]], int(r["abnormal"]), str(reh / "work")) for r in csv.DictReader(open(reh / "truth.csv"))
            if (reh / "work/results" / ids[r["file"]] / "result.json").exists()]
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(_rehearsal, todo, chunksize=4))
    y = np.array([r["doctor"] for r in rows])
    old, new = (np.array([r[k] if r[k] is not None else r["old"] for r in rows]) for k in ("old", "new"))
    rng, d = np.random.default_rng(153), []
    for _ in range(2000):
        b = np.concatenate([rng.choice(np.flatnonzero(y == c), int((y == c).sum())) for c in (0, 1)])
        d.append(roc_auc_score(y[b], new[b]) - roc_auc_score(y[b], old[b]))
    out = {"n": len(rows), "without_signal_score": [r["id"] for r in rows if r["new"] is None], "auc": {"old": roc_auc_score(y, old), "new": roc_auc_score(y, new), "difference_ci95": np.quantile(d, [.025, .975]).tolist()}}
    for k in ("old", "new"):
        v = np.array([r[f"{k}_abnormal"] for r in rows], bool)
        out[k] = {"specificity": rate(int((~v[y == 0]).sum()), int((y == 0).sum())), "sensitivity": rate(int(v[y == 1].sum()), int((y == 1).sum())),
                  "by_age": {n: {"specificity": rate(int((~v[m & (y == 0)]).sum()), int((m & (y == 0)).sum())), "sensitivity": rate(int(v[m & (y == 1)].sum()), int((m & (y == 1)).sum()))}
                             for n, m in ((n, np.array([lo <= r["age"] < hi for r in rows])) for n, lo, hi in (("6-17", 6, 18), ("18-64", 18, 65), ("65+", 65, 200)))}}
    e = [json.loads(x) for x in ext.read_text().splitlines()]
    out["external"] = {"errors": [r for r in e if "error" in r]}
    for name, grp in (("ds003775", "C"), ("ds004504", "C"), ("ds004504", "A"), ("ds004504", "F")):
        g = [r for r in e if r["set"] == name and r["group"] == grp and "error" not in r]
        out["external"][f"{name}_{grp}"] = {"no_signal_score": sum(r["new"] is None for r in g), **{k: {"called_normal": rate(sum(not r[f"{k}_abnormal"] for r in g), len(g))} for k in ("old", "new")}}
    sp, se = out["new"]["specificity"], out["new"]["sensitivity"]
    out["decision"] = {"1_auc": out["auc"]["new"] > out["auc"]["old"] and out["auc"]["difference_ci95"][0] > -0.03, "2_verdict": sp[0] >= 0.77 and se[0] >= 0.80,
                       "3_other_centres": all(out["external"][k]["new"]["called_normal"][0] >= 0.90 for k in ("ds003775_C", "ds004504_C"))}
    out["adopt"] = all(out["decision"].values())
    out["pilot_criterion"] = {"specificity": sp[0] >= 0.80 and sp[1] >= 0.75, "sensitivity": se[0] >= 0.80 and se[1] >= 0.70}
    dst.write_text(json.dumps({**out, "rows": rows}, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    cmd, a = sys.argv[1], [Path(x) for x in sys.argv[2:]]
    if cmd == "fetch":
        with ThreadPoolExecutor(8) as ex:
            print(sum(1 for _ in ex.map(lambda t: t[0].fetch(t[1]), [(c, r) for c in clients().values() for r in c.records()])))
    elif cmd == "external":
        have = {(r["set"], r["subject"]) for r in map(json.loads, a[0].read_text().splitlines())} if a[0].exists() else set()
        jobs = [(n, r) for n, c in clients().items() for r in c.records() if (n, r.subject) not in have]
        with ProcessPoolExecutor(4) as ex, a[0].open("a") as f:
            for r in ex.map(_external, jobs):
                f.write(json.dumps(r, default=float) + "\n")
                f.flush()
    else:
        assess(*a)
