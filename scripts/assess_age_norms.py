"""Increment 208 (docs/preregistration_increment208.md).

    python scripts/assess_age_norms.py measure OUT.jsonl [--jobs 4]     # shares of the rhythms, one line per recording
    python scripts/assess_age_norms.py assess OUT.jsonl MODEL.json RESULT.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurolens.layer3_features.age_norms import cell_values, fit, outside, zscores  # noqa: E402

SEED, BOOT = 208, 2000


def items():
    from neurolens.datasets.ds004504 import Ds003775Client, Ds004504Client
    from neurolens.datasets.nmt import NMTClient

    c = NMTClient(ROOT / "data/nmt")
    have = {int(p.stem): p for p in (ROOT / "data/nmt").rglob("*.edf")}
    reh = set(json.loads((ROOT / "docs/increment152_ids.json").read_text())["record_ids"])
    out = []
    for r in c.labels():
        if r.record_id in have and r.age_years is not None and r.age_years >= 18 and not r.label_conflict:
            s = "T4" if r.abnormal else "T1" if r.loc != "train" or r.record_id in reh else "fit"
            out.append((s, str(r.record_id), r.age_years, str(have[r.record_id]), True))
    for name, cl in (("T2", Ds003775Client()), ("T3", Ds004504Client())):
        seen = set()
        for r in cl.records():
            if r.subject not in seen and r.age_years is not None and r.age_years >= 18 and (name == "T2" or r.group == "C"):
                seen.add(r.subject)
                out.append((name, r.subject, r.age_years, str(cl.fetch(r)), False))
    return out


def one(it):
    s, rid, age, path, nmt = it
    try:
        from neurolens.contracts.signal import PatientInfo
        from neurolens.datasets.nmt import AMPLITUDE_SCALE
        from neurolens.layer1_ingest.registry import ingest
        from neurolens.layer2_preprocess.filters import apply_filters
        from neurolens.layer3_features.regional import regional_series
        from neurolens.pipeline.config_loader import load_configs

        x = ingest(path, patient=PatientInfo(age_years=age))
        if nmt:
            x = x.model_copy(update={"signal": np.asarray(x.signal) * AMPLITUDE_SCALE})
        f = apply_filters(x, load_configs().filters)
        return {"set": s, "id": rid, "age": age, "v": cell_values(regional_series(f.signal, f.channel_names, f.sampling_rate_hz))}
    except Exception as e:  # noqa: BLE001 - listed in the report
        return {"set": s, "id": rid, "age": age, "v": {}, "error": repr(e)[:200]}


def auc(pos, neg):
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def assess(src, model_f, out_f):
    rows = [json.loads(x) for x in Path(src).read_text().splitlines()]
    lost = {s: [r["id"] for r in rows if r["set"] == s and len(r["v"]) < 40] for s in ("fit", "T1", "T2", "T3", "T4")}
    by = {s: [r for r in rows if r["set"] == s and len(r["v"]) == 40] for s in lost}
    tr = by["fit"]
    model = fit([r["age"] for r in tr], [r["v"] for r in tr])
    count = lambda m, r: (lambda z: sum(abs(v) > 1.96 for v in z.values()) if len(z) == 40 else None)(zscores(m, r["age"], r["v"]))  # noqa: E731
    part = np.random.default_rng(SEED).permutation(len(tr)) % 10
    own = []
    for k in range(10):
        m = fit([r["age"] for r, p in zip(tr, part) if p != k], [r["v"] for r, p in zip(tr, part) if p != k])
        own += [c for r, p in zip(tr, part) if p == k and (c := count(m, r)) is not None]
    limit = float(np.percentile(own, 97.5))
    model["record_limit"] = limit
    res = {"fit": len(tr), "record_limit": limit, "own_outside": float(np.mean(own)) / 40}
    c = {s: [x for r in by[s] if (x := count(model, r)) is not None] for s in ("T1", "T2", "T3", "T4")}
    for s, x in c.items():
        res[s] = {"n": len(x), "not_used": len(by[s]) - len(x), "too_short_or_failed": len(lost[s]), "outside": float(np.mean(x)) / 40, "marked": float(np.mean(np.array(x) > limit))}
    rng, a, b = np.random.default_rng(SEED), np.array(c["T4"]), np.array(c["T1"])
    boot = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(BOOT)]
    res["auc"], res["auc_ci"] = auc(a, b), [float(v) for v in np.percentile(boot, [2.5, 97.5])]
    res["conditions"] = {"1_same_device": .03 <= res["T1"]["outside"] <= .07, "2_other_devices": res["T2"]["outside"] <= .10 and res["T3"]["outside"] <= .10,
                         "3_useful": res["auc"] >= .70 and res["auc_ci"][0] >= .60 and res["T1"]["marked"] <= .10}
    Path(model_f).write_text(json.dumps(model) + "\n")
    Path(out_f).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as ex, open(sys.argv[2], "w") as f:
            for i, r in enumerate(ex.map(one, items(), chunksize=4)):
                f.write(json.dumps(r) + "\n")
                if i % 100 == 0:
                    f.flush()
    else:
        assess(*sys.argv[2:5])
