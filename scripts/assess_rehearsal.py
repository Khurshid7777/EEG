"""Increment 152: independent recount of the rehearsal (does not use pilot_collect) and the odds of the real pilot.

    python scripts/assess_rehearsal.py WORK_DIR DIR/truth.csv docs/increment152_ids.json OUT.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_run import file_problems  # noqa: E402

CRIT = {"specificity": (0.80, 0.75), "sensitivity": (0.80, 0.70)}      # protocol section 3


def ci(k, n):
    return [round(float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, 3), round(float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0, 3)] if n else None


def rate(hit):
    k, n = int(sum(hit)), len(hit)
    return {"k": k, "n": n, "share": round(k / n, 3) if n else None, "ci": ci(k, n)}


def block(rows):
    a = [r for r in rows if r["system"] is not None]
    return {"specificity": rate([not r["system"] for r in a if not r["doctor"]]), "sensitivity": rate([r["system"] for r in a if r["doctor"]]), "no_verdict": len(rows) - len(a)}


def met(b):
    return {k: bool(b[k]["n"] and b[k]["share"] >= c and b[k]["ci"][0] >= lo) for k, (c, lo) in CRIT.items()}


def odds(kind, n, truth):
    """Chance that a pilot with n records passes the protocol's criterion when the true rate is `truth`."""
    c, lo = CRIT[kind]
    k = np.arange(n + 1)
    low = np.where(k > 0, beta.ppf(0.025, np.maximum(k, 1), n - k + 1), 0.0)
    return round(float(binom.pmf(k[(k / n >= c) & (low >= lo)], n, truth).sum()), 3)


def main(argv):
    work, truth_f, ids_f, out = map(Path, argv[1:5])
    doctor = {r["file"]: r["abnormal"] == "1" for r in csv.DictReader(open(truth_f, encoding="utf-8"))}
    ids = json.loads(ids_f.read_text())["record_ids"]
    fresh = set(json.loads((Path(__file__).resolve().parents[1] / "docs/increment56_nmt_fresh_ids.json").read_text())["record_ids"])
    status = json.loads((work / "status.json").read_text(encoding="utf-8"))
    pid = {r["file"]: r["id"] for r in csv.DictReader(open(work / "id_map.csv", encoding="utf-8"))}
    ages = {r["file"]: float(r["age_years"]) for r in csv.DictReader(open(truth_f.parent / "in/ages.csv", encoding="utf-8"))}
    rows = []
    for f, i in pid.items():
        p = work / "results" / i / "result.json"
        d = json.loads(p.read_text(encoding="utf-8")) if status[i]["ok"] else {}
        src = ids[int(f[4:8]) - 1]
        rows.append({"id": i, "doctor": doctor[f], "system": (d.get("record_score") or {}).get("abnormal"), "age": ages[f], "source": "increment56" if src in fresh else "nmt_eval",
                     "critical": [c["code"] for c in d.get("critical_findings", [])], "spikes": sum(e["code"] in ("spike", "sharp_wave", "spike_wave", "polyspike") for e in d.get("events", [])), "minutes": round(d["recording"]["duration_s"] / 60, 1) if d else None,
                     "seconds": status[i]["seconds"], "refused": file_problems(truth_f.parent / "in" / f, str(ages[f]))})
    ok = [r for r in rows if not r["refused"]]
    ok_first = sorted(ok, key=lambda r: r["id"])[:50]
    o = {"n": len(rows), "processed": sum(s["ok"] for s in status.values()), "seconds_median": float(np.median([r["seconds"] for r in ok])),
         "first_50_accepted": block(ok_first), "accepted_by_intake": {"n": len(ok), **block(ok), "criteria_met": met(block(ok))},
         "refused": {r["id"]: r["refused"] for r in rows if r["refused"]},
         "by_source": {s: block([r for r in ok if r["source"] == s]) for s in ("nmt_eval", "increment56")},
         "by_age": {n: block([r for r in ok if a <= r["age"] < b]) for n, a, b in (("6-17", 6, 18), ("18-64", 18, 65), ("65+", 65, 200))},
         "critical_when_doctor_normal": {r["id"]: r["critical"] for r in rows if r["critical"] and not r["doctor"]},
         "critical_share": {k: rate([bool(r["critical"]) for r in ok if r["doctor"] == v]) for k, v in (("doctor_normal", False), ("doctor_abnormal", True))},
         "seizure_candidate_share": {k: rate(["seizure_candidate" in r["critical"] for r in ok if r["doctor"] == v]) for k, v in (("doctor_normal", False), ("doctor_abnormal", True))},
         "spike_share": {k: rate([r["spikes"] > 0 for r in ok if r["doctor"] == v]) for k, v in (("doctor_normal", False), ("doctor_abnormal", True))},
         "odds": {k: {str(n): {str(t): odds(k, n, t) for t in (0.70, 0.72, 0.75, 0.80, 0.82, 0.85, 0.88, 0.90)} for n in ns} for k, ns in (("specificity", (200, 400)), ("sensitivity", (100, 200)))}}
    out.write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: o[k] for k in o if k not in ("odds", "refused", "critical_when_doctor_normal")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv)
