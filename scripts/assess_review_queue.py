"""Increment 187: where recordings with a real seizure stand in the queue of a simulated day (docs/preregistration_increment187.md).

    python scripts/assess_review_queue.py run WORK_DIR        python scripts/assess_review_queue.py report WORK_DIR
"""
import csv
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
LENGTH, LEAD, FAR = 1200, 480, 1800


def siena():
    """(name, file, start of the piece, kind)"""
    import pyedflib
    from assess_alarm_reference import seizures

    by, rng = {}, random.Random(187)
    for f, a, b in seizures():
        if "chb" not in f.name:
            by.setdefault(f, []).append((a, b))
    for f, sz in sorted(by.items()):
        with pyedflib.EdfReader(str(f)) as r:
            total = r.getFileDuration()
        sz = [(a, b) for a, b in sz if b <= total]
        for a, _ in sz:
            yield f"{f.stem}_{int(a)}_sz", f, max(0, min(int(a) - LEAD, int(total) - LENGTH)), "seizure"
        free = [t for t in range(0, int(total) - LENGTH, 60) if all(t + LENGTH < a - FAR or t > b + FAR for a, b in sz)]
        for t in rng.sample(free, min(len(sz), len(free))):
            yield f"{f.stem}_{t}_free", f, t, "control"


def nmt():
    d = json.loads((ROOT / "docs/increment152_ids.json").read_text())["record_ids"]
    with open(ROOT / "data/nmt/Labels.csv", newline="", encoding="utf-8-sig") as fh:
        rows = {next(iter(r.values())).strip().zfill(7)[:7]: r for r in csv.DictReader(fh)}
    ages = {k: next((v for c, v in r.items() if c and "age" in c.lower()), None) for k, r in rows.items()}
    for kind, n in (("normal", 45), ("abnormal", 15)):
        x = sorted(p for i in d if (p := ROOT / "data/nmt" / kind / f"{int(i):07d}.edf").exists())
        random.Random(187).shuffle(x)
        k = 0
        for p in x:
            import pyedflib

            with pyedflib.EdfReader(str(p)) as r:                    # the header amplitude of NMT is 100 times too small (D43): no file check here
                ok = r.getFileDuration() >= 600
            if k < n and ok and float(ages.get(p.stem) or 0) >= 6:
                k += 1
                yield {"name": f"nmt_{p.stem}", "path": str(p.relative_to(ROOT)), "id": p.stem, "set": "nmt_" + kind, "age": float(ages[p.stem]), "kind": kind}


def cut(path, a, out, loud=1.0):
    import pyedflib

    with pyedflib.EdfReader(str(path)) as r:
        n, heads, data, fs0 = min(LENGTH, int(r.getFileDuration()) - a), [], [], int(round(r.getSampleFrequency(0)))
        for i in range(r.signals_in_file):
            lab = r.getLabel(i)
            if int(round(r.getSampleFrequency(i))) != fs0 or not lab.strip("-. ") or lab in [h["label"] for h in heads]:
                continue
            x = r.readSignal(i, a * fs0, n * fs0)
            x[:25 * fs0] *= loud                                     # a louder beginning (increment 188)
            hi = float(max(1.0, np.ceil(np.abs(x).max())))
            heads.append({"label": lab, "dimension": r.getPhysicalDimension(i), "sample_frequency": fs0, "physical_min": -hi, "physical_max": hi, "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""})
            data.append(x)
    w = pyedflib.EdfWriter(str(out), len(data), file_type=pyedflib.FILETYPE_EDF)
    w.setSignalHeaders(heads)
    w.writeSamples(data)
    w.close()


def one(job):
    from neurolens.contracts.signal import PatientInfo
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.outputs.review_queue import place
    from neurolens.pipeline import Pipeline

    if "start" in job:
        tmp = Path(job["tmp"])
        cut(ROOT / job["path"], job["start"], tmp)
        sig = ingest(tmp, patient=PatientInfo(age_years=40))
        tmp.unlink()
    else:
        from assess_bandwidth import load

        sig = load(job)
    pipe = Pipeline(provider_pref="deterministic")
    r = pipe.analyze_signal(sig).result_json
    return {"name": job["name"], "kind": job["kind"], "score": r["record_score"] and r["record_score"]["probability"], **place(r, pipe.cfg.thresholds)}


def run(work):
    work.mkdir(parents=True, exist_ok=True)
    out = work / "rows.jsonl"
    done = {json.loads(x)["name"] for x in out.read_text().splitlines()} if out.exists() else set()
    jobs = [{"name": n, "path": str(f.relative_to(ROOT)), "start": int(a), "kind": k, "tmp": str(work / f"{n}.edf")} for n, f, a, k in siena()] + list(nmt())
    print({k: sum(j["kind"] == k for j in jobs) for k in ("seizure", "control", "normal", "abnormal")}, flush=True)
    with ProcessPoolExecutor(4) as pool, open(out, "a") as fh:
        for r in pool.map(one, [j for j in jobs if j["name"] not in done]):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()


def report(work):
    rows = [json.loads(x) for x in (work / "rows.jsonl").read_text().splitlines()]
    by, rng = {k: [r for r in rows if r["kind"] == k] for k in ("seizure", "control", "normal", "abnormal")}, random.Random(187)
    pos = lambda r: (r["group"], r["severity"], -r["margin"], rng.random())  # noqa: E731
    for k, v in by.items():
        print(k, len(v), "groups:", {g: sum(r["group"] == g for r in v) for g in range(1, 5)})
    top = {}
    for k in ("seizure", "control"):
        hit, places = 0, []
        for _ in range(2000):
            r = rng.choice(by[k])
            day = sorted([r, *rng.sample(by["normal"], 14), *rng.sample(by["abnormal"], 5)], key=pos)
            places.append(day.index(r) + 1)
            hit += places[-1] <= 5
        top[k] = hit / 2000
        print(f"{k}: among the first 5 of 20 on {100 * top[k]:.0f}% of days, median place {np.median(places):.0f}")
    pairs = [pos(a) < pos(n) for a in by["abnormal"] for n in by["normal"]]
    low = sum(r["group"] == 4 for r in by["seizure"])
    print(f"O1 {top['seizure']:.2f} (>= 0.70)  O2 {top['seizure'] - top['control']:+.2f} (>= 0.20)  O3 {np.mean(pairs):.2f} (>= 0.80)  O4 {low}/{len(by['seizure'])} (<= 10%)")
    who = sorted({r["name"][:4] for r in by["seizure"]})
    print("patient: median group of seizures / of control", {p: [float(np.median([r["group"] for r in by[k] if r["name"].startswith(p)] or [np.nan])) for k in ("seizure", "control")] for p in who})


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](Path(sys.argv[2]))
